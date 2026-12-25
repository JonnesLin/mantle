# Measurements

These speeds were measured with Mantle in December 2026 (at commit 42735b8). What was measured with its predecessor, the engine inside a fork of
verl that Mantle is written from, is marked.

The machine, unless noted: eight H200 NVL (141 GB each) in two groups of four that are joined by NVLink, no fast link between the groups. The
data: 900 UltraChat conversations with 1.1 million tokens, loss on assistant turns only. An optimizer step covers 64 conversations unless noted, and
the first four steps do not count. MFU: the FLOPs of the model's matrix products (6 per weight and token for full fine-tuning, 4 for LoRA) and of
attention, over the card's peak of 835 TFLOP/s in bf16. Recomputation does not count.

## Dense models

| Model | | tokens/s | MFU | peak memory per GPU |
|---|---|---:|---:|---:|
| Qwen3.8-27B | full | 23,882 | 55.2% | 133 GB |
| | LoRA r 16, all linear layers | 35,196 | 54.4% | 120 GB |
| Qwen3-14B | full | 47,340 | 60.5% | 100 GB |
| | LoRA r 16, all linear layers | 67,018 | 57.6% | 61 GB |
| a 32.8B model of Qwen3-32B's shape, random weights | full | 19,127 | 56.0% | 138 GB |
| | LoRA r 16, all linear layers | 29,290 | 57.7% | 127 GB |
| Qwen3.5-9B | full | 78,604 | 56.3% | 70 GB |

Other frameworks with the 27B on the same machine and data, each at the best settings found for it:

| | tokens/s | layout |
|---|---:|---|
| Megatron Bridge 0.6.2 (Megatron-Core 0.19.2) | 17,475 | tensor parallel in a group, two pipeline stages of 34 and 30 layers, every stage in two parts |
| | 17,442 | the same without the parts |
| | 17,224 | 32 layers per stage |
| PyTorch FSDP2 | 12,512 | one copy of the weights per group, compiled layers |
| Hugging Face Trainer | 7,456 | one copy of the weights per group |

- Megatron ran in a minimal training loop, with its own model, weight conversion and recipe options. Its loss on the first batch is 3.457, Mantle's
  3.456. [NVIDIA's own benchmark](https://docs.nvidia.com/nemo/megatron-bridge/latest/models/qwen/qwen3.8-27b.html) of the model gives 1,784 tokens/s
  per GPU on 16 H100 SXM; here it is 2,184.
- The models of the other two let the first three tokens of a packed conversation see the end of the one before (transformers without the package
  `causal_conv1d`), so their loss came out too low: 2.83 instead of 3.45 for the first batch. The amount of work is the same.

Small models do not gain from streaming: Qwen3-1.7B reached 45% of the peak and Qwen3-0.6B 26% (predecessor), and they train on one GPU anyway.

## Mixtures of experts

Qwen3.6-35B-A3B with its real weights, full fine-tuning, tokens/s of the eight GPUs:

| | 256 conversations per step | 64 per step | weights / moments |
|---|---:|---:|---|
| Mantle (`micro_tokens: auto`, `exchange: micro`) | 128,762 | 106,448 | fp32 / fp32 |
| with `moments: bf16` | 134,745 | | fp32 / bf16 |
| Halo 1.3.1 | 77,994 | 38,654 | bf16 with stochastic rounding / bf16 |
| Megatron Bridge 0.6.2 (Megatron-Core 0.19.2) | 71,537 | 52,266 | fp32 / fp32 |
| with bf16 moments | 72,769 | | fp32 / bf16 |
| PyTorch FSDP2 | 51,048 | 14,849 | fp32 / fp32 |

Mantle's rows are 29 - 36% of the peak. That is less than what dense models reach because the model is narrow (2,048): its matrix products take
half of a step, and elementwise and recurrent kernels take a third.

In the same job, the predecessor reached 116,154 (bf16 moments) and 85,064 (64 conversations). Mantle queues the transfers in another
order ([design](design.md), idea 1), and its micro-batches are larger.

LoRA r 16 on the same model with 256 conversations per step: 177,864 tokens/s, 32.2% of the peak. Full fine-tuning of a model of Qwen3-30B-A3B's shape
with random weights, also with 256: 125,033 tokens/s, 36.8%.

What moving the tokens gains over moving the expert weights (`engine.expert_parallel` on and off), with 256 conversations per step:

| | tokens per micro-batch, on and off | on | off | |
|---|---|---:|---:|---:|
| Qwen3.6-35B-A3B, `moments: bf16` | 5,500 | 100,837 | 77,060 | +31% |
|  | 21,248 and 19,456 (`auto`) | 134,758 | 114,475 | +18% |
| Qwen3-30B-A3B's shape, random weights | 5,500 | 97,443 | 87,156 | +12% |
|  | 18,176 and 16,640 (`auto`) | 113,361 | 125,158 | -9% |
| the same with `moments: bf16` | 23,296 and 22,272 (`auto`) | 115,148 | 134,278 | -14% |
| Qwen3.6-35B-A3B, LoRA r 16 | 40,192 and 40,960 (`auto`) | 175,017 | 177,904 | -2% |

## Other links between the GPUs

### Four GPUs that are all joined by NVLink

One group of the same machine, without a slow link. With the first 32 of the 27B's 64 layers and 32 conversations per step, each GPU has as many
tokens and as much optimizer state as when the whole model runs on eight:

| | tokens/s | share of the peak |
|---|---:|---:|
| Mantle | 22,911 | 55.6% |
| Megatron Bridge, the best of three layouts | 19,246 | 46.7% |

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
keeps 86% of its speed with the 27B. Megatron Bridge trained the 27B at 7,640 tokens/s on this machine, in the best of four layouts. Full fine-tuning of a
mixture of experts needs NVLink: the tokens' way to the experts and back is on the critical path.

## Checks on GPUs

The checks in [tests/gpu](../tests/gpu) pass on H200 NVL GPUs: every kernel against its formulas in float64, and 30 small trainings of a decoder, a
model with Gated DeltaNets and a mixture of experts, against the same training on CPU in fp32 and against each other.

Qwen3.5-9B with its real weights, one epoch on four GPUs in two groups, first with one engine and then with the other:

| | tokens/s | peak memory | validation loss before and after |
|---|---:|---:|---:|
| Mantle | 30,749 | 82 GB | 1.4207, 0.8795 |
| the predecessor | 30,699 | 86 GB | 1.4204, 0.8795 |

## Training results of the predecessor

- The export of a 27B trained for 26 steps, evaluated by transformers' own forward pass: a loss of 0.8724, the engine's own evaluation 0.8724.
  Qwen3-14B: 0.9003 and 0.8999. Qwen3-1.7B: 1.3880 and 1.3873.
- A LoRA adapter trained on the 27B, loaded by PEFT onto transformers' modules: 0.8650 and 0.8651.
- Qwen3.6-35B-A3B, one epoch with expert parallelism: from 2.640 to 0.8407; the export by transformers' forward pass 0.8411.
- Adapters on the last layers only are faster per step (1.4 times at half the depth) and smaller, but at equal training time all layers gave the
  lower loss (27B: 0.8545 for all, 0.8701 for the upper half, 0.9319 for the upper quarter).
- A bf16 export of merged adapters loses what is smaller than bf16's resolution: 1.2718 instead of 1.2643 for Qwen3-1.7B. Export merged models in
  fp32 (`checkpoint.export: fp32`), or keep the adapter.

## What is different in Mantle

- Qwen3.5's layers are its own; the predecessor ran transformers' modules with their forward functions replaced. The kernels are the same, except
  that the norm of q and k takes its 1 / sqrt from the kernel and not from PyTorch's operators, which moves the last bit of a few values.
- `engine.recompute: 2` also covers the Gated DeltaNet's q, k, v and the gated attention's q, k and output. In the predecessor's packaged version that
  part was switched off by mistake.
- Two passes over the Gated DeltaNet's largest tensor per layer are gone (autograd's backward pass of an index).
- `engine.micro_tokens: auto` counts what a token keeps in memory from the model's shape. The predecessor's estimate was up to 40% too high, so its
  micro-batches were smaller.
