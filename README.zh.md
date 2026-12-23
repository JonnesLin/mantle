<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img src="docs/assets/logo.svg" width="42" alt="">
  </picture>
  Mantle
</h1>

Mantle 在一台机器的几张 GPU 上微调单卡放不下的语言模型。每张卡只存一部分权重。一层的完整权重在这层运行之前从其他卡收集过来，用完就释放；
反向继续算下面几层的时候，这一层的梯度已经在汇总，新权重已经在计算。传输由 GPU 的拷贝引擎完成，计算单元留给矩阵乘。训练结果等同于带精确
全局梯度裁剪的 AdamW。

[English](README.md) · [技术报告](report/mantle.pdf)（英文） · [核心想法](docs/design.zh.md) · [实测](docs/measurements.md)（英文）

**现状**：Mantle 是把一个在 verl 分支里开发、实测过的引擎重写成独立的包。在 CPU 上对照过 transformers、PEFT 和 torch.optim.AdamW，结果和
前身逐位相同。在 H200 上，内核和它们代替的算子一致，小模型的训练和 CPU 上 fp32 的一致；Qwen3.5-9B 和前身在同样的卡上各训练一遍，验证损失相同，
速度也相同。本页的速度是前身的，正在用 Mantle 重测。

![Mantle 的微调吞吐量，占 GPU 峰值的比例](docs/assets/throughput.png)

同样的 8 张 H200 NVL，全参数微调，token/s：

| | Mantle | Megatron Bridge | Halo | PyTorch FSDP2 |
|---|---:|---:|---:|---:|
| Qwen3.8-27B，每步 64 段对话 | **23,771** | 15,677 | | 12,512 |
| Qwen3.6-35B-A3B，每步 256 段对话 | **106,864** | 69,998 | 77,994 | 51,048 |
| Qwen3.6-35B-A3B，每步 64 段对话 | **84,366** | 51,106 | 38,654 | 14,849 |

Halo 只用 bf16 训练，其余都保留 fp32 主权重和动量。各个框架怎么跑的、比较时要注意什么，见 [docs/measurements.md](docs/measurements.md)（英文）。

## 安装

Python 3.10 以上，一台机器上能互相访问显存的 NVIDIA GPU。组内最好有 NVLink；只有 PCIe 也能跑，但[慢一些](docs/measurements.md#without-nvlink)。

```bash
pip install -e .            # torch、transformers、safetensors、numpy、pyyaml
pip install triton flash-attn flash-linear-attention      # 有 GPU 时；flash-linear-attention 只有 Qwen3.5 需要
```

PyPI 上有一个同名但无关的包 `mantle`，请从这个目录安装。

## 用法

```bash
# 1. 数据集（.parquet 或 .jsonl，聊天消息或纯文本）-> token 仓库
mantle prepare --model <模型目录> --input data.parquet --out data/train --train-on assistant

# 2. 训练：每张可见的 GPU 一个进程
mantle train my.yaml [键=值 ...]                          # --print 只看展开后的配置

# 3. 停下以后接着跑
mantle train my.yaml resume=auto

# 检查点 -> Hugging Face 模型（训练结束时也会自动写到 <out>/export）
mantle export <out>/checkpoints/step_00000100 <目录>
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

更多例子在 [examples/](examples)。所有的键、默认值和含义在 [mantle/config.py](mantle/config.py)，写错的键会报错。怎么用机器写在 `engine` 一段里，
`mantle knobs` 列出能设的全部开关。默认设置会自己识别 GPU 的分组，并按剩下的显存决定一次跑多少 token。

输出目录里有 `config.json`、`steps.jsonl`（每步一行：损失、梯度范数、学习率、token 数、秒数、显存）、`result.json`、`checkpoints/` 和 `export/`。

**会被收走的作业**：`SIGTERM` 或 `SIGUSR1`、文件 `<out>/STOP`、`train.max_minutes`，都会让训练跑完当前这一步、存检查点、以 0 退出。续训的结果和
从没停过的逐位相同。

## 能训练什么

| | |
|---|---|
| 模型 | Llama、Mistral、Qwen2 / 2.5、Qwen3、Qwen3-MoE、Qwen3.5 以及 `model_type` 相同的后续型号（Gated DeltaNet 加注意力，稠密或混合专家）。多模态检查点只训练语言模型，其余原样带过去 |
| 训练什么 | 全部参数；或 LoRA（rsLoRA、DoRA、dropout、只挂最后几层、另外全量训练几个模块） |
| 损失 | 交叉熵，由掩码决定哪些 token 算；`pg_k1`：用教师的对数概率做在线蒸馏 |
| 优化器 | AdamW，fp32 主权重，精确的全局梯度裁剪；预热，然后不变、线性或余弦 |
| 文件 | 读写 Hugging Face 检查点和 PEFT 适配器；自己的检查点可以换任意数量的 GPU 读回 |

混合专家模型不用专门设置：是专家的权重去找 token，还是 token 去找专家，按微批里每个 token 对应多少专家参数来定。

自己的进程里放不下引擎的训练器（比如强化学习框架的 worker）可以把它当子进程用：[mantle/sidecar.py](mantle/sidecar.py)。

## 限制

- 一台机器。按设计，多台机器只是更多的组，但机器之间的传输还没有写。
- 一组 GPU 要放得下一整份 bf16 权重；全部 GPU 加起来要放得下 fp32 主权重和动量，27B 参数是 324 GB。
- 不重算整层，一次能跑多少 token 由显存决定。比这更长的对话会被截断。
- 完整的检查点很大。`checkpoint.moments: bf16` 或 `none` 可以小一些。开始之前和每次存盘之前都会检查剩余空间。
- 不支持滑动窗口注意力、默认以外的旋转位置编码、SiLU 以外的激活。

## 代码

```
mantle/
  __main__  launch  config  knobs       命令行；每张 GPU 一个进程；训练什么；怎么用机器
  trainer  sidecar                      引擎外面的两个程序：训练循环；给别的训练器当子进程
  data  planning  prepare  schedule     哪些 token、在哪一步、在哪张卡上；学习率
  checkpoint                            存盘、续训、导出
  engine/                               一个 rank：模型怎么流过 GPU。每个文件只依赖排在它前面的
    settings machine loss units counters      配置；分组；损失；模型是一排单元；每个 rank 走到了哪
    group workers cross                       组内的拷贝；排队的线程；跨组的一切
    load weights update gradients graph       初始权重；权重进来；更新；梯度出去；接进 autograd
    experts                                   token 去找专家
    staging memory watch step state           小张量；放得下多少；看门狗和计时；一步；两步之间
  models/                               引擎向模型要什么，以及现有的这一族
  lora                                  线性层上的适配器
  kernels/                              自己写的 GPU 内核，以及同样的公式用 PyTorch 算子再写一遍
tests/  tests/gpu/  examples/  bench/
```

`import mantle.engine` 会让这个进程成为一个 rank：建进程组、开共享内存、读权重。只有 trainer 和 sidecar 这样做。

## 检查

```bash
pytest tests                                    # 约 10 分钟，不需要 GPU：8 个进程，float64
python tests/gpu/check_kernels.py --time        # 一张 GPU：每个内核对照 float64 的公式
python tests/gpu/check_engine.py <目录>         # 2、4 或 8 张 GPU：小规模训练对照 CPU
```

8 个进程的训练要等于单进程里 transformers（或 PEFT）的模型加 torch.optim.AdamW 的训练，差别不超过求和顺序带来的误差；每种模型、一步的
每种跑法都查。只在 GPU 上才有的部分用替身跑：引擎的 CUDA 分支跑在假的 GPU 上，内核的源码由一个 Triton 语言的解释器执行。每类检查还会故意
埋一个错误（[tests/plants.py](tests/plants.py)），必须抓得住。

## 引用

```bibtex
@techreport{lin2026mantle,
  author = {Jinhong Lin},
  title  = {Mantle: Toward the Hardware Limit of Large Language Model Training},
  year   = {2026},
  month  = dec,
  url    = {https://github.com/JonnesLin/mantle}
}
```

## 许可证

Copyright (c) 2026 Jinhong Lin。[MITNC-1.0](LICENSE)，标识符 `LicenseRef-MITNC-1.0`：除正文第 2 条排除的一方之外，对所有人都是 MIT 的条款。
因为有这条排除，它不是 OSI 意义上的开源许可证。拷贝和衍生作品都要保留这条排除，条文里点名包括由它衍生的训练权重、数据集和基准（第 1 条）。
它不限制独立用户用什么工具工作（第 2 条 c 款）。
