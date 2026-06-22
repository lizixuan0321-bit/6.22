import math
import os
import time
import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.meter import Meter
from common.utils import by, compute_accuracy, load_model, num_workers, setup_run
from common.episode_forward import msfin_episode_forward
from common.dataloader.samplers import CategoriesSampler
from common.dataloader.data_utils import dataset_builder
from models.msfin import MSFIN


def evaluate(epoch, model, loader, args=None, set='val'):
    model.eval()

    loss_meter = Meter()
    acc_meter = Meter()

    label = torch.arange(args.way, dtype=torch.long, device='cuda').repeat(args.query)

    tqdm_gen = tqdm.tqdm(loader)

    # Side-channel inference timing (test phase only). Read-only: does not change
    # logits, accuracy, sampling, or the return values; gated by -measure_infer_time.
    measure_time = getattr(args, 'measure_infer_time', False) and set == 'test'
    infer_times = []

    with torch.no_grad():
        for i, (data, train_labels) in enumerate(tqdm_gen, 1):
            data = data.cuda()
            if measure_time:
                torch.cuda.synchronize()
                _t0 = time.perf_counter()
                logits = msfin_episode_forward(model, data, args)
                torch.cuda.synchronize()
                infer_times.append(time.perf_counter() - _t0)
            else:
                logits = msfin_episode_forward(model, data, args)
            loss = F.cross_entropy(logits, label)
            acc = compute_accuracy(logits, label)

            loss_meter.update(loss.item())
            acc_meter.update(acc)
            tqdm_gen.set_description(
                f'[{set:^5}] epo:{epoch!s:>3} | avg.loss:{loss_meter.avg():.4f} | avg.acc:{by(acc_meter.avg())} (curr:{acc:.3f})'
            )

    if measure_time and infer_times:
        warmup = min(len(infer_times) - 1, max(1, len(infer_times) // 50))
        kept = infer_times[warmup:]
        n = len(kept)
        mean_s = sum(kept) / n
        if n > 1:
            var = sum((t - mean_s) ** 2 for t in kept) / (n - 1)
            ci95_ms = 1.96 * math.sqrt(var) / math.sqrt(n) * 1000.0
        else:
            ci95_ms = 0.0
        print(
            f'[Infer Time] mean per-episode forward: {mean_s * 1000.0:.3f} ms '
            f'+- {ci95_ms:.3f} (n={n}, warmup skipped={warmup}, model forward only)'
        )

    return loss_meter.avg(), acc_meter.avg(), acc_meter.confidence_interval()


def test_main(model, args):
    model = load_model(model, os.path.join(args.save_path, 'max_acc.pth'))

    Dataset = dataset_builder(args)
    test_set = Dataset('test', args)
    nw = num_workers()
    sampler = CategoriesSampler(test_set.label, args.test_episode, args.way, args.shot + args.query)
    test_loader = DataLoader(test_set, batch_sampler=sampler, num_workers=nw, pin_memory=True)

    _, test_acc, test_ci = evaluate('best', model, test_loader, args, set='test')
    print(f'[final] epo:{"best":>3} | {by(test_acc)} +- {test_ci:.3f}')

    return test_acc, test_ci


if __name__ == '__main__':
    args = setup_run(arg_mode='test')
    dataset_builder(args)
    model = MSFIN(args, use_dsconv=args.use_dsconv).cuda()
    model = nn.DataParallel(model, device_ids=args.device_ids)
    test_main(model, args)
