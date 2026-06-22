#!/usr/bin/env python3
"""
Table 6-style complexity: Mem (single-episode peak), FLOPs, Params.

  - Flops(G):  thop MACs, excludes backbone — thop(full episode forward) − thop(encoder), eval/no_grad, dummy tensors.

  - Params(M): Full model (backbone + head), before optional checkpoint load.

  - Mem(G):    **Single episode** inference peak: after episode-shaped **warmup** (`msfin_episode_forward`),
               `reset_peak_memory_stats()`, one `eval`+`no_grad` episode forward on **real test images**
               (one sampled meta-batch), then `max_memory_allocated() / 1024**3`.

**Time** (Table 6) is **not** measured here — it is **val `evaluate` wall time** during training
(mean of epochs 2–6, seconds). Run `train.py` with `-report_table6_infer_time`.

Checkpoint: `-extra_dir` / `-ckpt` for Mem/FLOPs (weights affect numerical path only; Params unchanged).

Usage:
  python scripts/table6_complexity.py -dataset cub -data_root ./data -gpu 0 -extra_dir your_run -shot 1
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common.dataloader.data_utils import dataset_builder
from common.dataloader.samplers import CategoriesSampler
from common.episode_forward import msfin_episode_forward
from common.utils import load_model, num_workers, set_seed
from models.msfin import MSFIN


def _params_m(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


class _FullEpisode(nn.Module):
    """Wrap the multi-stage episode forward as a single forward so thop can hook it."""

    def __init__(self, model, args):
        super().__init__()
        self.model = model
        self.args = args

    def forward(self, x):
        return msfin_episode_forward(self.model, x, self.args)


def _thop_macs(module: nn.Module, inp: torch.Tensor):
    """Return thop MAC count for one forward of `module` on `inp` (0.0 on failure)."""
    try:
        from thop import profile as thop_profile

        macs, _ = thop_profile(module, inputs=(inp,), verbose=False)
        return float(macs)
    except Exception as e:
        print(f'[warn] thop FLOPs failed ({e}); reporting 0.0')
        return 0.0


def main():
    p = argparse.ArgumentParser(description='Table 6: Mem + FLOPs + Params (single-episode Mem on test sample).')
    p.add_argument('-dataset', type=str, default='cub')
    p.add_argument('-data_root', type=str, default='./data')
    p.add_argument('-gpu', type=str, default='0')
    p.add_argument('-shot', type=int, default=1)
    p.add_argument('-query', type=int, default=15)
    p.add_argument('-way', type=int, default=5)
    p.add_argument('-num_token', type=int, default=4)
    p.add_argument('-temperature', type=float, default=0.2)
    p.add_argument('-temperature_attn', type=float, default=2.0)
    p.add_argument('-lamb', type=float, default=1.5)
    p.add_argument('-split_seed', type=int, default=1993)
    p.add_argument('-seed', type=int, default=1)
    p.add_argument(
        '-warmup_passes',
        type=int,
        default=3,
        help='Single-episode forwards before Mem peak measurement (stabilize CUDA).',
    )
    p.add_argument(
        '-extra_dir',
        type=str,
        default=None,
        help='Training run name; loads ./saves/{dataset}/{shot_*}/{extra_dir}/max_acc.pth if present.',
    )
    p.add_argument('-ckpt', type=str, default=None, help='Explicit checkpoint path (overrides extra_dir).')
    args = p.parse_args()

    args.device_ids = [0]
    if not hasattr(args, 'image_size') or args.image_size is None:
        args.image_size = 84

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    set_seed(args.seed)

    nw = num_workers()
    device = torch.device('cuda')

    Dataset = dataset_builder(args)
    testset = Dataset('test', args)
    one_sampler = CategoriesSampler(testset.label, 1, args.way, args.shot + args.query)
    one_loader = DataLoader(dataset=testset, batch_sampler=one_sampler, num_workers=nw, pin_memory=True)
    ep_data, _ = next(iter(one_loader))
    ep_data = ep_data.cuda()

    base = MSFIN(args, use_dsconv=getattr(args, 'use_dsconv', True)).to(device)
    total_params = _params_m(base)
    model = nn.DataParallel(base)

    ckpt_path = args.ckpt
    if ckpt_path is None and args.extra_dir:
        save_path = os.path.join('./saves', args.dataset, f'shot_{args.shot}', args.extra_dir)
        cand = os.path.join(save_path, 'max_acc.pth')
        if os.path.isfile(cand):
            ckpt_path = cand

    if ckpt_path and os.path.isfile(ckpt_path):
        load_model(model, ckpt_path)
        print(f'[ckpt] Loaded {ckpt_path}\n')
    else:
        print(
            '[warn] No checkpoint loaded (use -ckpt or -extra_dir). '
            'Mem/FLOPs use random init weights.\n'
        )

    n_img = args.way * (args.shot + args.query)
    dummy = torch.randn(n_img, 3, args.image_size, args.image_size, device=device)

    model.eval()

    # -------- Flops(G): thop MACs, excluding backbone (full episode - encoder) --------
    with torch.no_grad():
        macs_full = _thop_macs(_FullEpisode(model, args), dummy)
        model.module.mode = 'encoder'
        macs_enc = _thop_macs(model.module.encoder, dummy)
    gflops_head = max(macs_full - macs_enc, 0.0) / 1e9

    # -------- Warmup: single-episode forwards --------
    with torch.no_grad():
        for _ in range(max(0, args.warmup_passes)):
            msfin_episode_forward(model, ep_data, args)
    torch.cuda.synchronize()

    # -------- Mem(G): one episode forward after reset --------
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    with torch.no_grad():
        msfin_episode_forward(model, ep_data, args)
    torch.cuda.synchronize()
    mem_gb = torch.cuda.max_memory_allocated() / (1024**3)

    print()
    print('=== Table 6 (Mem + FLOPs + Params; single-episode Mem on test-split batch) ===')
    print(f'  Flops(G)  [thop MACs, excl. backbone]: {gflops_head:.3f}     (paper ResNet12 MFSI-Net: 2.445)')
    print(f'  Params(M) [full model]:    {total_params:.3f}     (paper: 12.77)')
    print(f'  Mem(G)    [1× episode infer]:      {mem_gb:.3f}     (paper: 4.63)')
    print()
    print('Time (Table 6): not printed here — use training val evaluate (mean epochs 2–6, seconds):')
    print('  python train.py ... -report_table6_infer_time')
    print('  Paper absolute Time may still differ (val_episode, batch, hardware).')
    print()
    print('Protocol:')
    print('  - Mem: eval + no_grad, one meta-batch from test split (CategoriesSampler n_batch=1).')
    print('  - FLOPs: thop MACs on dummy tensors (same episode shape), full episode - encoder.')
    print('  - Time(ms): run test.py with -measure_infer_time (mean per-episode forward over test set).')


if __name__ == '__main__':
    main()
