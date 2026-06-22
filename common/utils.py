import argparse
import os
import platform
import random
import re

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_accuracy(logits, label):
    pred = logits.argmax(dim=1)
    return (pred == label).float().mean().item() * 100.0


def detect_grad_nan(model):
    for _, p in model.named_parameters():
        if p.grad is not None and torch.isnan(p.grad).any():
            raise RuntimeError('NaN gradient')


def by(x):
    """Format accuracy (already in percent from compute_accuracy)."""
    return f'{x:.2f}'


def get_resume_file(save_path):
    if not os.path.isdir(save_path):
        return None
    files = [f for f in os.listdir(save_path) if f.endswith('.pth')]
    if not files:
        return None

    def key_fn(name):
        m = re.match(r'^(\d+)\.pth$', name)
        if m:
            return int(m.group(1)), name
        if name == 'max_acc.pth':
            return 10**9, name
        return -1, name

    files.sort(key=key_fn)
    return os.path.join(save_path, files[-1])


def load_model(model, path):
    tmp = torch.load(path, map_location='cpu')
    state = tmp['params']
    model.load_state_dict(state, strict=True)
    return model


def setup_run(arg_mode='train'):
    parser = argparse.ArgumentParser()
    parser.add_argument('-batch', type=int, default=64, help='aux loader batch size & episode divisor')
    parser.add_argument('-dataset', type=str, default='cub')
    parser.add_argument('-data_root', type=str, default='./data', help='parent directory of dataset folders')
    parser.add_argument('-gpu', type=str, default='0')
    parser.add_argument('-extra_dir', type=str, default='run0')
    parser.add_argument('-temperature_attn', type=float, default=2.0, help='paper t in FIN (softmax temperature)')
    parser.add_argument('-temperature', type=float, default=0.2, help='paper τ after cosine similarity')
    parser.add_argument('-lamb', type=float, default=1.5, help='paper λ balancing losses')
    parser.add_argument('-num_token', type=int, default=4, help='paper n tokenizer maps (FSN)')
    parser.add_argument('-shot', type=int, default=1)
    parser.add_argument('-query', type=int, default=15)
    parser.add_argument('-way', type=int, default=5)
    parser.add_argument('-lr', type=float, default=0.1)
    parser.add_argument('-gamma', type=float, default=0.1, help='LR multiplier at epochs 60 and 70 (paper: tenfold -> 0.1)')
    parser.add_argument('-milestones', type=str, default='60,70', help='unused; kept for shell compatibility')
    parser.add_argument('-max_epoch', type=int, default=80)
    parser.add_argument('-save_freq', type=int, default=10)
    parser.add_argument('-val_episode', type=int, default=600)
    parser.add_argument('-test_episode', type=int, default=2000)
    parser.add_argument('-seed', type=int, default=1)
    parser.add_argument('-split_seed', type=int, default=1993, help='controls train/val/test class split')
    parser.add_argument('-resume', action='store_true')
    parser.add_argument('-start_epoch', type=int, default=1)
    parser.add_argument('-image_size', type=int, default=84)
    parser.add_argument('--wandb', action='store_true', help='enable Weights & Biases logging')
    parser.add_argument(
        '-measure_val_time',
        action='store_true',
        help='print validation wall time each epoch (CUDA sync)',
    )
    parser.add_argument(
        '-report_table6_infer_time',
        action='store_true',
        help='Table 6 Time(S): mean val evaluate wall time for epochs 2-6 (train step not timed; CUDA sync)',
    )
    parser.add_argument(
        '-measure_infer_time',
        action='store_true',
        help='test phase: print mean per-episode forward time in ms (CUDA sync, read-only; accuracy unchanged)',
    )
    # Logit KD on aux FC (num_class-way); T_kd is NOT args.temperature (τ) or temperature_attn (t).
    parser.add_argument('-T_kd', type=float, default=4.0, help='logit distillation temperature')
    parser.add_argument('-alpha', type=float, default=0.5, help='CE weight in aux KD loss; KD weight is 1-alpha')
    parser.add_argument(
        '-teacher_ckpt',
        type=str,
        default='',
        help='path to frozen teacher max_acc.pth; empty disables KD',
    )
    parser.set_defaults(use_dsconv=True)
    parser.add_argument(
        '-no_dsconv',
        action='store_false',
        dest='use_dsconv',
        help='student uses standard conv in backbone layer4 + MSFN (ablation)',
    )

    args = parser.parse_args()
    args.no_wandb = not args.wandb

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    args.device_ids = [0]

    args.save_path = os.path.join('./saves', args.dataset, f'shot_{args.shot}', args.extra_dir)
    os.makedirs(args.save_path, exist_ok=True)

    if arg_mode == 'test':
        return args

    if not args.no_wandb:
        import wandb

        wandb.init(project='mfsinet', name=f'{args.dataset}_{args.extra_dir}', config=vars(args))

    return args


def num_workers():
    return 0 if platform.system() == 'Windows' else 8
