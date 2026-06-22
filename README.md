# MFSI-Net (MSFIN) training code

Implementation matches the paper *Few-shot fine-grained image classification based on multi-scale selecting and feature interacting* (MFSI-Net): ResNet-12 backbone, 84×84 inputs, λ=1.5, attention temperature *t*=2.0, similarity temperature τ=0.2, tokenizer count *n*=4 (use `-num_token 2` on WHU-RS19), SGD *lr*=0.1, weight decay 5e-4, lr ×0.1 at epochs **60** and **70**, 80 epochs total, 15 queries per class, 2000 test episodes.

## Environment

```bash
pip install -r requirements.txt
```

## Data layout

Set `-data_root` to the parent directory. Expected paths:

| Dataset | Path under `data_root` | Paper split (classes) |
|---------|------------------------|----------------------|
| CUB-200-2011 | `cub/images/<class_folders>` | 100 / 50 / 50 |
| Stanford Dogs | `dogs/Images/<class_folders>` | 70 / 20 / 30 |
| Stanford Cars | `cars/<class_folders>` | 130 / 17 / 49 |
| UCM | `UCM/Images/...` | 10 / 5 / 6 |
| WHU-19 | `WHU19/Images/...` | 9 / 5 / 5 |
| AID | `AID/Images/...` | 15 / 5 / 10 |

For CUB, you can symlink e.g. `data/cub` → `CUB_200_2011` if the folder is named `CUB_200_2011` and contains `images/`.

## Train / test

```bash
python train.py -batch 64 -dataset cub -gpu 0 -extra_dir your_run \
  -temperature_attn 2.0 -lamb 1.5 -num_token 4 -data_root ./data
```

Log **validation wall time** per epoch (CUDA sync):

```bash
python train.py ... -measure_val_time
```

```bash
python test.py -batch 64 -dataset cub -gpu 0 -extra_dir your_run \
  -temperature_attn 2.0 -lamb 1.5 -num_token 4 -shot 1 -data_root ./data
```

## Table 6

**Time** 与 **Mem / FLOPs / Params** 分开测量，避免混用两种口径：

- **Time(S)**（Table 6 官方）：训练时 **仅对 `evaluate`（val）** 墙钟时间计时（前后 `CUDA synchronize`），取 **epoch 2–6** 的平均，单位 **秒**。开启 **`train.py -report_table6_infer_time`**；训练步本身不计入。
- **`scripts/table6_complexity.py`**：只报 **Flops(G)、Params(M)、Mem(G)**。其中 **Mem** 与 FLOPs 同为 **单 episode** 粒度：在 **test** 划分上采样一个 meta-batch，`warmup_passes` 次单 episode 前向后 `reset_peak_memory_stats()`，再 1 次前向读 **`max_memory_allocated()/1024³`**。与整集 `test.py` 不同。
- **权重**（脚本）：`-extra_dir your_run` 或 `-ckpt path` 加载 `max_acc.pth`；不传则为随机初始化并打警告。

```bash
python scripts/table6_complexity.py -dataset cub -data_root ./data -gpu 0 -shot 1 \
  -extra_dir your_run -warmup_passes 3
```

整集精度仍以 `test.py` 为准；论文 Table 6 绝对时间仍可能因 `val_episode`、`batch`、硬件等与你的训练不完全一致。

## Table 4 / 5 reference numbers (from paper)

- Table 4 (ResNet-12): CUB **80.70 ± 0.42** (1-shot), **91.30 ± 0.24** (5-shot); Dogs **76.35 ± 0.45** / **88.17 ± 0.26**; Cars **85.60 ± 0.37** / **95.26 ± 0.16**.
- Table 5 last row (1-shot): UCM **61.70**, WHU **73.00**, CUB **80.70**, Dogs **76.35**, Cars **85.60** (± CI in paper).

Exact reproduction depends on dataset version, split seed, and hardware; default class split uses `-split_seed 1993`.

## Note

Only the files under `models/` (`msfin.py`, `msfn.py`, `backbone_res12.py`) are frozen as the method core; training, data, and metrics live under `common/`, `train.py`, and `test.py`.
