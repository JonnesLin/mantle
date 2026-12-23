<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img src="docs/assets/logo.svg" width="42" alt="">
  </picture>
  Mantle
</h1>

Mantle fine-tunes language models that are too large for one GPU on the GPUs of a single machine. Each GPU stores a share of the weights. The
complete weights of a layer are gathered from the other GPUs shortly before the layer runs and are freed afterwards. While the backward pass
continues with the layers below, the gradient of the layer is reduced and its new weights are computed. The transfers use the copy engines of the
GPUs, so the compute units stay free for the matrix products. The result is that of AdamW with exact clipping of the global gradient norm.

[中文](README.zh.md) · [technical report](report/mantle.pdf) · [the ideas behind it](docs/design.md) · [measurements](docs/measurements.md)

**Status.** Mantle is a rewrite, as a package of its own, of an engine that was developed and measured inside a fork of verl. On CPU it is checked
against transformers, PEFT and torch.optim.AdamW, and gives its predecessor's results bit for bit. On H200 GPUs its kernels agree with the
operators they replace, small models train as they do on CPU in fp32, and Qwen3.5-9B trained side by side with the predecessor reached the same
validation loss at the same speed. The speeds on this page are the predecessor's and are being measured again with Mantle.

![Fine-tuning throughput of Mantle, as a share of the GPUs' peak throughput](docs/assets/throughput.png)

Full fine-tuning on the same eight H200 NVL GPUs, in tokens per second:

| | Mantle | Megatron Bridge | Halo | PyTorch FSDP2 |
|---|---:|---:|---:|---:|
| Qwen3.8-27B, 64 conversations per step | **23,771** | 15,677 | | 12,512 |
| Qwen3.6-35B-A3B, 256 conversations per step | **106,864** | 69,998 | 77,994 | 51,048 |
| Qwen3.6-35B-A3B, 64 conversations per step | **84,366** | 51,106 | 38,654 | 14,849 |

Halo trains in bf16 only, the others keep fp32 master weights and moments. [docs/measurements.md](docs/measurements.md) says how each of them was
run and what to keep in mind when comparing them.

## Install

Python 3.10 or later, and NVIDIA GPUs of one machine that can reach each other's memory. The groups should be joined by NVLink. Over PCIe alone
Mantle works, but [slower](docs/measurements.md#without-nvlink).

```bash
pip install -e .            # torch, transformers, safetensors, numpy, pyyaml
pip install triton flash-attn flash-linear-attention      # on GPUs; flash-linear-attention only for Qwen3.5
```

There is an unrelated package called `mantle` on PyPI: install from this directory.

## Use

```bash
# 1. a dataset (.parquet or .jsonl with chat messages, or plain text) as a token store
mantle prepare --model <model dir> --input data.parquet --out data/train --train-on assistant

# 2. train: one process per visible GPU
mantle train my.yaml [key=value ...]                      # --print shows the resolved configuration

# 3. go on after a stop
mantle train my.yaml resume=auto

# a checkpoint as a Hugging Face model (a run also writes one to <out>/export when it ends)
mantle export <out>/checkpoints/step_00000100 <dir>
```

```yaml
out: runs/my_run
model: {path: /models/Qwen3-14B}
data: {train: data/train, val: data/val, batch_docs: 64}
train: {epochs: 2}
optim: {lr: 1e-5, warmup_steps: 20, schedule: cosine, weight_decay: 0.01, clip: 1.0}
eval: {every_steps: 50}
checkpoint: {every_minutes: 30}
```

[examples/](examples) has more. Every key, its default and what it means is in [mantle/config.py](mantle/config.py); an unknown key is an error.
How a run uses the machine is the `engine` section, and `mantle knobs` lists what can be set there. The defaults find the groups of GPUs and
the number of tokens that fit by themselves.

A run's directory holds `config.json`, `steps.jsonl` (a line per step: loss, gradient norm, learning rate, tokens, seconds, memory),
`result.json`, `checkpoints/` and `export/`.

**Jobs that can be taken away.** `SIGTERM` or `SIGUSR1`, a file `<out>/STOP` or `train.max_minutes` make a run finish its step, write a checkpoint
and exit with status 0. Resumed, it has the same bits as a run that was never stopped.

## What it can train

| | |
|---|---|
| Models | Llama, Mistral, Qwen2 / 2.5, Qwen3, Qwen3-MoE, Qwen3.5 and its successors with the same `model_type` (Gated DeltaNet and attention; dense or mixture of experts). Of a multimodal checkpoint the language model; the rest is carried over |
| What is trained | all parameters; or LoRA (rsLoRA, DoRA, dropout, the last layers only, other modules in full next to it) |
| Loss | cross entropy on the tokens that a mask chooses; `pg_k1`, on-policy distillation from a teacher's log-probabilities |
| Optimizer | AdamW with fp32 master weights and exact clipping of the global gradient norm; warm-up, then constant, linear or cosine |
| Files | Hugging Face checkpoints in and out, PEFT adapters in and out. Its own checkpoints can be read by any number of GPUs |

A mixture of experts needs no settings of its own. Mantle chooses whether the experts' weights go to the tokens or the tokens to the experts,
by the number of expert parameters per token of a micro-batch.

A trainer that cannot host the engine in its own process, a reinforcement-learning framework's worker for example, runs it as a child:
[mantle/sidecar.py](mantle/sidecar.py).

## Limits

- One machine. By design several machines would only be more groups, but the transport between machines is not written.
- A group of GPUs has to hold the bf16 weights once, and all GPUs together the fp32 master weights and moments: 324 GB for 27B parameters.
- Layers are not recomputed; the memory decides how many tokens run at once. A conversation longer than that is cut off.
- Full checkpoints are large. `checkpoint.moments: bf16` or `none` makes them smaller. The free space is checked before a run starts and before
  every save.
- Sliding-window attention, other rotary embeddings than the default and other activations than SiLU are not supported.

## The code

```
mantle/
  __main__  launch  config  knobs       the command line; one process per GPU; what is trained; how the machine is used
  trainer  sidecar                      the two programs around the engine: the training loop; a child of another trainer
  data  planning  prepare  schedule     which tokens, in which step, on which GPU; the learning rate
  checkpoint                            storing, resuming, exporting
  engine/                               one rank: how the model flows through the GPUs. Every file builds only on those above it
    settings machine loss units counters      the configuration; the groups; the losses; the model as a row of units; how far everybody is
    group workers cross                       copies inside a group; the threads that queue them; all that crosses between the groups
    load weights update gradients graph       the first weights; weights in; the update; gradients out; a unit inside autograd
    experts                                   the tokens go to the experts
    staging memory watch step state           small tensors; what fits; watchdog and timings; a step; between two steps
  models/                               what the engine asks of a model, and the one family there is
  lora                                  adapters on linear layers
  kernels/                              the GPU code written here, and all of it once more in PyTorch operators
tests/  tests/gpu/  examples/  bench/
```

Importing `mantle.engine` makes the process a rank: it joins the process group, opens the shared memory and loads the weights. Only the trainer and
the sidecar do that.

## Checks

```bash
pytest tests                                    # about 10 minutes, no GPU: 8 processes in float64
python tests/gpu/check_kernels.py --time        # one GPU: every kernel against its formulas in float64
python tests/gpu/check_engine.py <dir>          # 2, 4 or 8 GPUs: small trainings against the CPU's
```

The training by 8 processes has to equal the training by transformers' (or PEFT's) model and torch.optim.AdamW in one process, within what the
order of a sum changes, for every kind of model and every way that a step can run. What only exists on a GPU is run on stand-ins: the engine's
CUDA branches on a pretend GPU, the kernels' source by an interpreter of Triton's language. Each family of checks is also run with an error
planted ([tests/plants.py](tests/plants.py)), which it has to notice.

## Citation

```bibtex
@techreport{lin2026mantle,
  author = {Jinhong Lin},
  title  = {Mantle: Toward the Hardware Limit of Large Language Model Training},
  year   = {2026},
  month  = dec,
  url    = {https://github.com/JonnesLin/mantle}
}
```

## Licence

Copyright (c) 2026 Jinhong Lin. [MITNC-1.0](LICENSE), `LicenseRef-MITNC-1.0`: the terms of the MIT licence for everybody but the party that its
section 2 excludes. Because of that exclusion it is not an open-source licence in the sense of the OSI. Copies and derivative works, which its text
says include trained weights, datasets and benchmarks derived from the work, have to keep the exclusion (section 1). Nothing in it restricts which
tools an independent user works with (section 2 c).
