# Measurements

**What these numbers are.** They were measured in December 2026 with the engine that Mantle is written from, a package inside a fork of verl.
Mantle has the same schedule and, but for what is noted at the end, the same kernels, and gives the same bits on CPU. What was measured with
Mantle itself stands under [Mantle's own runs](#mantles-own-runs).

The machine, unless noted: eight H200 NVL (141 GB each) in two groups of four that are joined by NVLink, no fast link between the groups. The
data: UltraChat conversations, loss on assistant turns only. MFU: the FLOPs of the model's matrix products (6 per weight and token for full
fine-tuning, 4 for LoRA) and of attention, over the card's peak of 835 TFLOP/s in bf16. Recomputation does not count.

## Dense models

| Model | | tokens/s | MFU | peak memory per GPU |
|---|---|---:|---:|---:|
| Qwen3.8-27B | full | 23,771 | 55.0% | 141 GB |
| | LoRA r 16, all linear layers | 33,322 | 51% | 77 GB |
| Qwen3-14B | full | 47,222 | 60.4% | 100 GB |
| | LoRA r 16, all linear layers | 66,277 | 57.0% | 62 GB |
| a 32.8B model of Qwen3-32B's shape, random weights | full | 18,227 | 53.4% | 129 GB |

64 conversations per step. With other frameworks on the same machine and data, each at the best settings found for it, the 27B reached 15,677
tokens/s with Megatron Bridge (tensor and pipeline parallel, inside verl's trainer), 12,512 with PyTorch FSDP2 (one copy of the weights per group,
compiled layers) and 7,456 with the Hugging Face Trainer. Two things to know about these numbers:

- verl's trainer checks values and builds the output head's whole result in fp32 in every micro-batch. That is not Megatron's work, and Megatron
  by itself is likely faster. The loss of its first step was also too high (8.0 - 9.5), for a reason that was not found.
  [NVIDIA's own benchmark](https://docs.nvidia.com/nemo/megatron-bridge/latest/models/qwen/qwen3.8-27b.html) of the model gives 1,784 tokens/s per GPU
  on 16 H100 SXM; here it was 1,960.
- The models of the other two let the first three tokens of a packed conversation see the end of the one before (transformers without the package
  `causal_conv1d`), so their loss came out too low: 2.83 instead of 3.45 for the first batch. The amount of work is the same.

The 35B's runs below came later, with training loops of their own that were checked against transformers.

Small models do not gain from streaming: Qwen3-1.7B reached 45% of the peak and Qwen3-0.6B 26%, and they train on one GPU anyway.

One step of a 14.8B model on the compute stream of one GPU: matrix products 77%, attention 7%, own kernels 5%, other elementwise operators 1%,
idle 9%.

## Mixtures of experts

Qwen3.6-35B-A3B with its real weights, full fine-tuning, tokens/s of the eight GPUs:

| | 256 conversations per step | 64 per step | weights / moments |
|---|---:|---:|---|
| Mantle (`micro_tokens: auto`, `exchange: micro`) | 106,864 | 84,366 | fp32 / fp32 |
| with `moments: bf16` | 113,526 | | fp32 / bf16 |
| Halo 1.3.1 | 77,994 | 38,654 | bf16 with stochastic rounding / bf16 |
| Megatron Bridge 0.6.2 (Megatron-Core 0.19.2) | 69,998 | 51,106 | fp32 / fp32 |
| with bf16 moments | 72,641 | | fp32 / bf16 |
| PyTorch FSDP2 | 51,048 | 14,849 | fp32 / fp32 |

That is 29 - 31% of the peak, about half of what dense models reach: a layer's products are many small ones, every layer waits for the GPU
with the busiest experts, and a token's few FLOPs have to carry the same traffic of weights. These rows are from before the change of the
order of transfers described in [design](design.md) (idea 1), which gained 15 - 17% on a 14-layer model of this shape on four GPUs and 7% on
Qwen3.5-9B.

The node, two groups with a slow link between them, is the case that Mantle is built for. On eight fully connected GPUs the distance to
the others may be smaller; that was not measured.

## Training results

- The export of a 27B trained for 26 steps, evaluated by transformers' own forward pass: a loss of 0.8724, the engine's own evaluation 0.8724.
  Qwen3-14B: 0.9003 and 0.8999. Qwen3-1.7B: 1.3880 and 1.3873.
- A LoRA adapter trained on the 27B, loaded by PEFT onto transformers' modules: 0.8650 and 0.8651.
- Qwen3.6-35B-A3B, one epoch with expert parallelism: from 2.640 to 0.8407; the export by transformers' forward pass 0.8411.
- Adapters on the last layers only are faster per step (1.4 times at half the depth) and smaller, but at equal training time all layers gave the
  lower loss (27B: 0.8545 for all, 0.8701 for the upper half, 0.9319 for the upper quarter).
- A bf16 export of merged adapters loses what is smaller than bf16's resolution: 1.2718 instead of 1.2643 for Qwen3-1.7B. Export merged models in
  fp32 (`checkpoint.export: fp32`), or keep the adapter.

## Mantle's own runs

The checks in [tests/gpu](../tests/gpu) pass on H200 NVL GPUs: every kernel against its formulas in float64, and 30 small trainings of a decoder, a
model with Gated DeltaNets and a mixture of experts, against the same training on CPU in fp32 and against each other.

Qwen3.5-9B with its real weights, one epoch on four GPUs in two groups, first with one engine and then with the other:

| | tokens/s | peak memory | validation loss before and after |
|---|---:|---:|---:|
| Mantle | 30,749 | 82 GB | 1.4207, 0.8795 |
| the predecessor | 30,699 | 86 GB | 1.4204, 0.8795 |

### Without NVLink

Eight H200 NVL whose only connection is PCIe, used as two groups of four, `micro_tokens: auto`; 64 conversations per step, 256 for LoRA on the
mixture of experts:

| Model | | tokens/s | share of the peak |
|---|---|---:|---:|
| Qwen3.8-27B | full | 9,333 | 21.6% |
| | LoRA r 16 | 30,373 | 46.9% |
| Qwen3-14B | full | 29,063 | 37.1% |
| | LoRA r 16 | 53,971 | 46.4% |
| a 32.8B model of Qwen3-32B's shape, random weights | full | 5,207 | 15.2% |
| | LoRA r 16 | 23,763 | 46.8% |
| Qwen3.6-35B-A3B | full | 8,862 | 2.4% |
| | LoRA r 16 | 100,261 | 18.1% |

What counts here is how often a step moves the weights, that is the number of its micro-batches. LoRA has the memory for one micro-batch per step and
comes close to its speed with NVLink. Megatron Bridge trained the 27B at 7,640 tokens/s on this machine, in the best of four layouts. Full fine-tuning of a
mixture of experts needs NVLink: the tokens' way to the experts and back is on the critical path.

## What is different in Mantle

- Qwen3.5's layers are its own; the predecessor ran transformers' modules with their forward functions replaced. The kernels are the same, except
  that the norm of q and k takes its 1 / sqrt from the kernel and not from PyTorch's operators, which moves the last bit of a few values.
- `engine.recompute: 2` also covers the Gated DeltaNet's q, k, v and the gated attention's q, k and output. In the predecessor's packaged version that
  part was switched off by mistake, so the memory figures above for Qwen3.5 are too high by about a tenth of the activations.
- Two passes over the Gated DeltaNet's largest tensor per layer are gone (autograd's backward pass of an index).
