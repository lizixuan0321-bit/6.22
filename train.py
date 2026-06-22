import itertools
import os
import time
import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import wandb

from common.meter import Meter
from common.utils import compute_accuracy, get_resume_file, load_model, num_workers, set_seed, setup_run
from common.episode_forward import msfin_episode_forward
from common.dataloader.samplers import CategoriesSampler
from common.dataloader.data_utils import dataset_builder
from models.msfin import MSFIN
from test import evaluate, test_main


def logit_kd_loss(student_logits, teacher_logits, T_kd):
    s = F.log_softmax(student_logits / T_kd, dim=1)
    t = F.softmax(teacher_logits / T_kd, dim=1)
    return F.kl_div(s, t, reduction='batchmean') * (T_kd ** 2)


def fc_aux_logits(model, data):
    model.module.mode = 'encoder'
    _, feat_aux = model(data)
    model.module.mode = 'fc'
    return model(feat_aux)


def load_teacher(args):
    if not args.teacher_ckpt:
        return None
    if not os.path.isfile(args.teacher_ckpt):
        raise FileNotFoundError(f'teacher checkpoint not found: {args.teacher_ckpt}')
    teacher = MSFIN(args, use_dsconv=False).cuda()
    teacher = nn.DataParallel(teacher, device_ids=args.device_ids)
    load_model(teacher, args.teacher_ckpt)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False
    print(f'[KD] frozen teacher loaded from {args.teacher_ckpt} (T_kd={args.T_kd}, alpha={args.alpha})')
    return teacher


def train(epoch, model, loader, optimizer, args=None, teacher=None):
    model.train()
    train_loader = loader['train_loader']
    train_loader_aux = loader['train_loader_aux']
    label = torch.arange(args.way, dtype=torch.long, device='cuda').repeat(args.query)
    loss_meter = Meter()
    acc_meter = Meter()
    k = args.way * args.shot

    tqdm_gen = tqdm.tqdm(train_loader)

    for i, ((data, train_labels), (data_aux, train_labels_aux)) in enumerate(
        zip(tqdm_gen, itertools.cycle(train_loader_aux)), 1
    ):
        data, train_labels = data.cuda(), train_labels.cuda()
        data_aux, train_labels_aux = data_aux.cuda(), train_labels_aux.cuda()

        out = msfin_episode_forward(model, data, args)
        logits, absolute_logits = out

        epi_loss = F.cross_entropy(logits, label)
        absolute_loss = F.cross_entropy(absolute_logits, train_labels[k:])

        # fc_forward expects encoder features (B, 640, H, W), not raw RGB (B, 3, H, W).
        logits_aux = fc_aux_logits(model, data_aux)
        if teacher is not None:
            with torch.no_grad():
                logits_aux_t = fc_aux_logits(teacher, data_aux)
            ce_aux = F.cross_entropy(logits_aux, train_labels_aux)
            kd_aux = logit_kd_loss(logits_aux, logits_aux_t, args.T_kd)
            loss_aux = args.alpha * ce_aux + (1.0 - args.alpha) * kd_aux + absolute_loss
        else:
            loss_aux = F.cross_entropy(logits_aux, train_labels_aux) + absolute_loss
        loss = args.lamb * epi_loss + loss_aux

        acc = compute_accuracy(logits, label)
        loss_meter.update(loss.item())
        acc_meter.update(acc)
        tqdm_gen.set_description(
            f'[train] epo:{epoch:>3} | avg.loss:{loss_meter.avg():.4f} | avg.acc:{acc_meter.avg():.3f} (curr:{acc:.3f})'
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()

    return loss_meter.avg(), acc_meter.avg(), acc_meter.confidence_interval()


def train_main(args):
    start_epoch = args.start_epoch
    stop_epoch = args.max_epoch
    max_acc, max_epoch = 0.0, 0
    set_seed(args.seed)

    Dataset = dataset_builder(args)
    trainset = Dataset('train', args)

    nw = num_workers()
    train_sampler = CategoriesSampler(
        trainset.label, len(trainset.data) // args.batch, args.way, args.shot + args.query
    )
    train_loader = DataLoader(dataset=trainset, batch_sampler=train_sampler, num_workers=nw, pin_memory=True)

    trainset_aux = Dataset('train', args)
    train_loader_aux = DataLoader(
        dataset=trainset_aux, batch_size=args.batch, shuffle=True, num_workers=nw, pin_memory=True
    )

    train_loaders = {'train_loader': train_loader, 'train_loader_aux': train_loader_aux}

    valset = Dataset('val', args)
    val_sampler = CategoriesSampler(valset.label, args.val_episode, args.way, args.shot + args.query)
    val_loader = DataLoader(dataset=valset, batch_sampler=val_sampler, num_workers=nw, pin_memory=True)
    val_loader = [x for x in val_loader]

    model = MSFIN(args, use_dsconv=args.use_dsconv).cuda()
    total = sum([param.nelement() for param in model.parameters()])
    print('Number  of parameter: % .2fM' % (total / 1e6))
    print(f'[model] student use_dsconv={args.use_dsconv}')
    model = nn.DataParallel(model, device_ids=args.device_ids)

    teacher = load_teacher(args)

    if args.resume:
        resume_file = get_resume_file(args.save_path)
        print('resume_file:', resume_file)
        if resume_file is not None:
            tmp = torch.load(resume_file)
            start_epoch = tmp['epoch'] + 1
            model.load_state_dict(tmp['params'])

    if not args.no_wandb:
        wandb.watch(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True, weight_decay=0.0005)

    table6_eval_times = []

    for epoch in range(start_epoch, stop_epoch + 1):
        epoch_start = time.time()
        train_loss, train_acc, _ = train(epoch, model, train_loaders, optimizer, args, teacher=teacher)

        if epoch in (60, 70):
            for param_group in optimizer.param_groups:
                param_group['lr'] *= args.gamma
                print(f'[ log ] lr decay at epoch {epoch} -> {param_group["lr"]:.6f}')

        torch.cuda.synchronize()
        t_val_start = time.perf_counter()
        val_loss, val_acc, _ = evaluate(epoch, model, val_loader, args, set='val')
        torch.cuda.synchronize()
        val_wall_s = time.perf_counter() - t_val_start

        if args.measure_val_time:
            print(f'[val time] epoch {epoch}: {val_wall_s:.4f} s')
        if getattr(args, 'report_table6_infer_time', False) and 2 <= epoch <= 6:
            table6_eval_times.append(val_wall_s)

        if not args.no_wandb:
            wandb.log(
                {'train/loss': train_loss, 'train/acc': train_acc, 'val/loss': val_loss, 'val/acc': val_acc},
                step=epoch,
            )

        if val_acc > max_acc:
            print(f'[ log ] *********A better model is found ({val_acc:.3f}) *********')
            max_acc, max_epoch = val_acc, epoch
            outfile = os.path.join(args.save_path, 'max_acc.pth')
            torch.save({'epoch': epoch, 'params': model.state_dict()}, outfile)

        if (epoch % args.save_freq == 0) or (epoch == stop_epoch):
            outfile = os.path.join(args.save_path, '{:d}.pth'.format(epoch))
            torch.save({'epoch': epoch, 'params': model.state_dict()}, outfile)

        epoch_time = time.time() - epoch_start
        print(f'[ log ] saving @ {args.save_path}')
        print(f'[ log ] roughly {(stop_epoch - epoch) / 3600.0 * epoch_time:.2f} h left\n')

    if getattr(args, 'report_table6_infer_time', False):
        if len(table6_eval_times) == 5:
            mean_t = sum(table6_eval_times) / len(table6_eval_times)
            print(f'[Table6 Time(S)] mean val evaluate only (epochs 2-6): {mean_t:.2f} s')
        elif table6_eval_times:
            mean_t = sum(table6_eval_times) / len(table6_eval_times)
            print(
                f'[Table6 Time(S)] partial val evaluate epochs 2-6 (n={len(table6_eval_times)}): '
                f'{mean_t:.2f} s'
            )
        else:
            print('[Table6 Time(S)] no samples in epochs 2-6 (check start_epoch / max_epoch).')

    return model


if __name__ == '__main__':
    args = setup_run(arg_mode='train')
    set_seed(args.seed)
    model = train_main(args)
    test_acc, test_ci = test_main(model, args)
    if not args.no_wandb:
        wandb.log({'test/acc': test_acc, 'test/confidence_interval': test_ci})
