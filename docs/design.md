# The ideas

The problem: fine-tune a model that does not fit on one GPU, every parameter of it, as fast as a machine with a few GPUs allows. For a
27B model the weights alone are 54 GB in bf16, and the fp32 master weights with AdamW's two moments are another 324 GB.

What a training step cannot avoid is its matrix products: every weight is multiplied once in the forward pass and twice in the
backward pass. How much work that is follows from the number of parameters and tokens, and the vendor's library already does it at the
rate the GPU can sustain. Everything else is what it costs to make those products happen: weights have to arrive, gradients have to be
summed, parameters updated, and between two products there is elementwise work. So the engine asks one question, over and over:

> **Can this be done without taking time from the products?** Hide it underneath them; else make it small; else merge it away.

The five ideas are the answers in five places. The first four are about speed, the fifth is the line that is not crossed.

| Idea | Where in the code |
|---|---|
| 1. The order is known, so everything is scheduled ahead | `engine/`: `weights`, `gradients`, `update`, `step`, `workers`, `counters` |
| 2. The machine is groups of GPUs, and the slow link carries only what must cross it | `engine/`: `machine`, `group`, `cross` |
| 3. Move weights or tokens, whichever is faster | `engine/units.py` (the choice), `engine/experts.py` |
| 4. Touch memory once, do nothing twice | `kernels/`; `engine/`: `graph`, `gradients`, `loss` |
| 5. Fast, but the same numbers | `tests/`, `engine/update.py`, `checkpoint.py` |

The numbers below were measured on H200 GPUs, most of them with the engine that Mantle is written from ([measurements](measurements.md)).

## 1. The order is known, so everything is scheduled ahead

To the engine a model is a row of **units**: the embedding, every layer, the output head. It does not know what is inside one. A step goes
through the row forwards and then backwards, so it is known in advance when a unit's weights will be needed and when its gradient will be
complete. There is no communication phase and no optimizer phase:

- a unit's weights are copied from the other GPUs shortly before its turn, and dropped right after it;
- its gradient is summed as soon as it exists, while the backward pass goes on;
- as soon as the gradient is final the unit is updated, and the new weights are on their way before the backward pass is over;
- the next step's inputs are uploaded during the last backward pass of this one.

**What follows.** A new feature first has to say where in the schedule it goes and who waits for it. The main thread launches computation
and nothing else; waiting is done by other threads. Inside a step there is no NCCL and no allocation from the driver.

**Evidence.** NCCL's kernels occupy compute units: a matrix product that overlaps one drops from 668 to 300 - 536 TFLOP/s, while direct
copies through the copy engines leave it at 666. Nearly all idle time that was found was a wrong order, not too much
work: a small copy queued behind gigabytes of large ones, too much submitted at once at the end of a step. Fixing the order made a
mixture-of-experts model 15 - 17% faster.

## 2. The machine is groups of GPUs, and the slow link carries only what must cross it

One number describes the hardware: how many GPUs a group has (`engine.group_size`). Inside a group the links are fast, between the groups
there is a slow one. Every group holds a whole copy of the weights, every GPU of it a share; the update is divided among all GPUs.
Gathering weights, summing gradients and moving tokens to experts stay inside a group. Between the groups only two things have to agree:
a step's gradients and the new weights. Their size depends on the model and not on the number of tokens.

**What follows.** Whatever wants to cross between the groups has to prove that it must. **Several machines are not a new case, only more
groups**: a machine is a group, the network is the slow link. Only `cross.py` and `counters.py` know how the groups are connected; for
machines these two would have to be written for a network, and the launcher for several hosts. That is not done.

**Evidence.** The same FSDP2 training of a 27B model ran at 6,800 tokens/s with the weights sharded over all eight GPUs and at 12,400 with
one copy per group of four. Through host memory that both sides map, the slow link carried 25 - 38 GB/s per GPU with all eight busy; the
direct copy from GPU to GPU 10.

**Its limit.** A group has to hold the weights once. And since a step's traffic between the groups is fixed, small steps pay for it: a 35B
mixture of experts reaches 35% of the peak with 256 conversations per step and 29% with 64.

## 3. Move weights or tokens, whichever is faster

A matrix product needs weights and activations on the same GPU, so one of them has to travel.

- A dense layer has 0.8 GB of weights that every token goes through, and they can be fetched ahead of time, underneath the computation.
  The weights come to the tokens.
- The experts of a mixture-of-experts layer have 1.6 GB, of which a token uses 8/256. The experts stay on the GPUs that own them and the
  tokens go there, 55 MB per GPU for 5,000 tokens. Tokens cannot be sent ahead of time, so this pays only when they are much the smaller side.

**What follows.** No kind of parallelism is assumed; the two sizes decide (`engine.expert_parallel: auto`).

**Evidence.** A 35B with 805 million expert parameters per layer gained 31% from moving the tokens with 5,500 of them per micro-batch and 18% with
20,000. A 30B with 604 million gained 12% with 5,500 and lost 9% with 17,000 and 14% with 23,000. Frozen experts have no gradient to sum, so with
LoRA their weights are cheaper to move than the tokens.

## 4. Touch memory once, do nothing twice

The elementwise work between two products costs what it takes to read and write the memory. So between two products there is one kernel: the
residual sum, the norm, the activation and the gate in one pass. The products themselves are the vendor's.

- A weight's gradient is written by the product straight to where the reduction reads it. It is never copied.
- The memory belongs to the activations (a GPU keeps only its share of the weights), so layers are not recomputed. With one exception: an
  activation that one cheap kernel can compute again from tensors that are kept anyway is not kept (`engine.recompute`).

**What follows.** A new elementwise operation has to be merged into a kernel that is there. A fill, a clearing or a copy that nobody asked for
is treated as a bug.

**Evidence.** One layer on one GPU: transformers' modules reached 49% of the peak, the merged kernels 58%, and 63% after the norm's backward
kernel had been written a second time. Zeros that autograd fills in for gradients that do not exist cost the whole engine 5%.

## 5. Fast, but the same numbers

The first four ideas change when and where something is computed, not what. The standard is the plainest version: one process, float64.

- Master weights and moments are fp32. Clipping is exact and global: the new weights are computed as if the step will not be clipped, and
  computed again if it is.
- A run that was stopped and resumed has the same bits as one that was not. Other groups, other micro-batches and other kernels differ by
  rounding only.
- Every check is run against a planted error, to see that it notices.
- What changes the numbers is off by default and says so in the table of knobs.

**What follows.** Some faster ways are not taken. Leaving out clipping gained 0.5% and trained worse (a loss of 1.00 instead of 0.85 after 28
steps). Weights kept in bf16 alone are smaller and faster and do not learn: 0.86 instead of 0.53 after 18 steps.

## Before adding something

1. Where in the schedule does it go? Who waits for it? (If the main thread has to, it is wrong.)
2. Does it cross between the groups? How many bytes per step?
3. Of the two things that could travel, does the one that costs less time?
4. Which memory does it read or write once more? Can it be merged into the kernel next to it?
5. What is the plain version, and has it been compared with that? With an error planted, does the check notice?

## Tried, and not taken

- **The optimizer's state in host memory.** The copies over PCIe compete with those between the GPUs for the same copy engines: two seconds
  more per step for a 27B model. A model whose state does not fit into all GPUs together would need it.
- **Cutting a layer across GPUs** (tensor parallelism) or **the model into stages** (a pipeline). Not needed while a group holds the weights.
- **Own kernels for the matrix products.** A grouped product for mixtures of experts was 6.8% slower than the library's.

## Relatives

None of the five ideas is new taken alone. Who had them before, and what differs here:

- **Updating inside the backward pass.** [Optimizer Fusion](https://arxiv.org/abs/2104.00237) (2021), the FSDP of DeepSeek's
  [Fire-Flyer](https://arxiv.org/abs/2408.14158) (2024), and [LayerStream](https://nebius.com/blog/posts/layerstream-moe-fine-tuning) (2026),
  which gives up global clipping for it. [SuperOffload](https://arxiv.org/abs/2509.21271) (2025) updates on the CPU before the norm is known and
  takes the update back if the step is clipped. Here only the rounded weights are computed ahead, so there is nothing to take back.
- **Communication without the GPU's compute units.** Fire-Flyer sums gradients on the CPU.
  [NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/bufferreg.html) can gather with the copy engines since version 2.28, but
  not sum with them.
- **A copy of the weights per group.** [MiCS](https://arxiv.org/abs/2205.00119) (2022), the hierarchical partition of DeepSpeed's
  [ZeRO++](https://arxiv.org/abs/2306.10209) (2023), PyTorch's HSDP.
- **Moving weights or tokens.** [Janus](https://doi.org/10.1145/3603269.3604869) (2023) has a formula that decides between experts and tokens,
  [RelayMoE](https://arxiv.org/abs/2610.07333) (2026) compares the two volumes when a training starts.
- **Streaming a model through the GPU layer by layer.** [MegaTrain](https://arxiv.org/abs/2604.05091) on one GPU,
  [SlideDP](https://arxiv.org/abs/2609.34162) on several and [NexTron](https://arxiv.org/abs/2612.20313) on many machines (all 2026) keep weights and
  optimizer state in host memory and update on the CPU, for models that do not fit into the GPUs. Mantle keeps them on the GPUs, and they have to
  fit.
- **Merged kernels, a loss in chunks.** [Liger](https://arxiv.org/abs/2410.10989) (2024), NVIDIA's Transformer Engine.
- **Checks with a measured tolerance and planted errors.** [TTrace](https://arxiv.org/abs/2506.09280) (2025) measures the tolerance,
  [Plumbline](https://arxiv.org/abs/2611.13393) (2026) does both.

What is done here is to put them on one schedule, and to keep the fifth idea.
