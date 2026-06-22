import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

_MEAN = [120.395 / 255.0, 115.827 / 255.0, 110.283 / 255.0]
_STD = [70.601 / 255.0, 68.154 / 255.0, 72.415 / 255.0]


def _train_tfms(size):
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(size),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(_MEAN, _STD),
        ]
    )


def _eval_tfms(size):
    return transforms.Compose(
        [
            transforms.Resize(size + 10),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(_MEAN, _STD),
        ]
    )


def _discover_images(root):
    if not os.path.isdir(root):
        raise FileNotFoundError(
            f"Dataset images directory not found: {root}\n"
            "Use -data_root pointing to the parent folder that contains the dataset subdirectories "
            "(see README.md)."
        )
    classes = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])
    paths, labels = [], []
    for li, cname in enumerate(classes):
        cdir = os.path.join(root, cname)
        for fn in sorted(os.listdir(cdir)):
            low = fn.lower()
            if low.endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                paths.append(os.path.join(cdir, fn))
                labels.append(li)
    return paths, labels


def _split_labels(num_classes, train_n, val_n, test_n, seed=1993):
    rng = np.random.RandomState(seed)
    assert train_n + val_n + test_n == num_classes
    perm = rng.permutation(num_classes)
    train_c = set(perm[:train_n].tolist())
    val_c = set(perm[train_n : train_n + val_n].tolist())
    test_c = set(perm[train_n + val_n :].tolist())
    return train_c, val_c, test_c


class MetaImageDataset(Dataset):
    def __init__(self, set_name, args, paths, labels, class_filter):
        self.set_name = set_name
        self.args = args
        size = int(getattr(args, 'image_size', 84))
        self.transform = _train_tfms(size) if set_name == 'train' else _eval_tfms(size)
        keep = [i for i, y in enumerate(labels) if y in class_filter]
        self.data = [paths[i] for i in keep]
        raw_labels = [labels[i] for i in keep]
        lut = {c: j for j, c in enumerate(sorted(class_filter))}
        self.label = [lut[y] for y in raw_labels]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        path = self.data[i]
        img = Image.open(path).convert('RGB')
        return self.transform(img), self.label[i]


_DATASETS = {
    'cub': dict(subdir='cub/images', train=100, val=50, test=50),
    'dogs': dict(subdir='dogs/Images', train=70, val=20, test=30),
    'cars': dict(subdir='cars', train=130, val=17, test=49),
    'ucm': dict(subdir='UCM/Images', train=10, val=5, test=6),
    'whu': dict(subdir='WHU19/Images', train=9, val=5, test=5),
    'aid': dict(subdir='AID/Images', train=15, val=5, test=10),
}


def dataset_builder(args):
    name = args.dataset.lower()
    if name not in _DATASETS:
        raise ValueError(f"Unknown dataset {args.dataset}. Choose from {list(_DATASETS)}.")

    cfg = _DATASETS[name]
    img_root = os.path.join(args.data_root, cfg['subdir'])
    paths, labels = _discover_images(img_root)
    num_classes = max(labels) + 1

    train_c, val_c, test_c = _split_labels(
        num_classes, cfg['train'], cfg['val'], cfg['test'], seed=args.split_seed
    )

    args.num_class = len(train_c)

    def Dataset(phase, a):
        if phase == 'train':
            return MetaImageDataset('train', a, paths, labels, train_c)
        if phase == 'val':
            return MetaImageDataset('val', a, paths, labels, val_c)
        if phase == 'test':
            return MetaImageDataset('test', a, paths, labels, test_c)
        raise ValueError(phase)

    return Dataset
