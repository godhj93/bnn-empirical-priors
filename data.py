"""Datasets, train/validation splits and OOD preprocessing for the paper."""

import os
from copy import copy
from pathlib import Path

import torch
from timm.data import create_transform
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.datasets.folder import pil_loader
from torchvision.transforms import InterpolationMode

# Number of classes and input resolution for the ID classifier.
DATASET_SPECS = {
    'cifar10': (10, 32),
    'imagenet100': (100, 224),
    'imagenet1k': (1000, 224),
}
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)
PAPER_OOD = {
    'cifar10': ('tinyimagenet', 'places', 'textures'),
    'imagenet100': ('ninco',),
    'imagenet1k': ('ninco', 'inaturalist', 'textures'),
}
OOD_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp', '.tif', '.tiff')
OOD_PATHS = {
    'tinyimagenet': 'tiny-imagenet-200/val',
    'places': 'Places/images',
    'textures': 'Textures/images',
    'ninco': 'NINCO/NINCO_OOD_classes',
    'inaturalist': 'iNaturalist/images',
}


class OODImages(Dataset):
    """Unlabelled image tree, including flat directories and nested classes."""

    def __init__(self, root, transform):
        if not root.is_dir():
            raise FileNotFoundError(f'OOD images not found in {root}. Check --ood-root.')
        self.files = []
        for folder, directories, names in os.walk(root, followlinks=True):
            directories.sort()
            self.files.extend(Path(folder) / name for name in sorted(names)
                              if name.lower().endswith(OOD_EXTENSIONS))
        if not self.files:
            raise ValueError(f'No OOD images in {root}')
        self.transform = transform

    def __getitem__(self, index):
        return self.transform(pil_loader(str(self.files[index]))), 0

    def __len__(self):
        return len(self.files)


def _imagenet_eval_transform(size):
    return transforms.Compose([
        transforms.Resize(int(size / 0.875), interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])


def get_ood_loaders(args, logger):
    """Load each OOD dataset with the ID classifier's resolution and normalization."""
    if not args.ood:
        return {}

    _, size = DATASET_SPECS[args.data]
    if args.data == 'cifar10':
        transform = transforms.Compose([
            transforms.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ])
    else:
        transform = _imagenet_eval_transform(size)

    if getattr(args, 'ood_root', None):
        roots = (Path(args.ood_root).expanduser(),)
    else:
        roots = (Path('data'), Path('.'), Path.home() / 'datasets',
                 Path.home() / 'Projects/datasets/imagenet_ood')

    loaders = {}
    for name in args.ood:
        relative = OOD_PATHS[name]
        directory = next((root / relative for root in roots if (root / relative).is_dir()),
                         roots[0] / relative)
        dataset = OODImages(directory, transform)
        logger.info('OOD %s: %d images from %s', name, len(dataset), directory)
        loaders[name] = DataLoader(dataset, batch_size=args.bs, num_workers=getattr(args, 'num_workers', 4),
                                   pin_memory=True)
    return loaders


def _cifar10_datasets(model, size):
    # The paper runs used different augmentation orders for ViT and ResNet.
    crop = transforms.RandomCrop(size, padding=4)
    flip = transforms.RandomHorizontalFlip()
    vit = model == 'vit-small'
    augment = [flip, crop] if vit else [crop, flip]
    resize = [] if vit else [transforms.Resize(size)]
    normalize = [transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD)]
    train = datasets.CIFAR10('./data/', train=True, transform=transforms.Compose(augment + normalize), download=True)
    test = datasets.CIFAR10('./data/', train=False, transform=transforms.Compose(resize + normalize), download=True)
    return train, test


def _imagenet_datasets(args, num_classes, size):
    root = getattr(args, 'data_root', None)
    folder = 'imagenet100' if args.data == 'imagenet100' else 'imagenet'
    directory = Path(root).expanduser().resolve() if root else Path.home() / 'datasets' / folder
    if not (directory / 'train').is_dir() or not (directory / 'val').is_dir():
        raise FileNotFoundError(f'Expected train/ and val/ under {directory}. Check --data-root.')

    augment = create_transform(
        input_size=(3, size, size), is_training=True,
        mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD,
        interpolation='bicubic', auto_augment='rand-m9-mstd0.5-inc1',
        re_prob=0.1, re_mode='pixel',
    )
    train = datasets.ImageFolder(directory / 'train', transform=augment)
    test = datasets.ImageFolder(directory / 'val', transform=_imagenet_eval_transform(size))
    if len(train.classes) != num_classes:
        raise ValueError(f'{args.data} requires {num_classes} classes, found {len(train.classes)} in {directory}/train')
    if train.class_to_idx != test.class_to_idx:
        raise ValueError(f'{args.data} train/val class mappings differ')
    return train, test


def get_dataset(args, logger, *, persistent_workers=True):
    """Return the ID training, validation and test loaders."""
    if args.data not in DATASET_SPECS:
        raise ValueError(f'Unknown training dataset: {args.data}')

    num_classes, size = DATASET_SPECS[args.data]
    imagenet = args.data != 'cifar10'
    ratio = getattr(args, 'val_ratio', 0.1)
    split_seed = getattr(args, 'split_seed', 42)
    if not 0 < ratio < 1:
        raise ValueError(f'val_ratio must be in (0, 1), got {ratio}')

    if imagenet:
        train, test = _imagenet_datasets(args, num_classes, size)
    else:
        train, test = _cifar10_datasets(args.model, size)

    # Share the image data and class index, but never augment the validation subset.
    val = copy(train)
    val.transform = test.transform
    split_generator = torch.Generator().manual_seed(split_seed)
    indices = torch.randperm(len(train), generator=split_generator).tolist()
    cut = len(train) - int(len(train) * ratio)
    train, val = Subset(train, indices[:cut]), Subset(val, indices[cut:])
    logger.info('%s split | Train: %d, Val: %d, Test: %d, Split seed: %d',
                args.data, len(train), len(val), len(test), split_seed)

    workers = getattr(args, 'num_workers', 8 if imagenet else 4)
    options = dict(batch_size=args.bs, num_workers=workers, pin_memory=imagenet,
                   generator=torch.Generator().manual_seed(args.seed))
    if imagenet and workers > 0:
        options['prefetch_factor'] = getattr(args, 'prefetch_factor', 2)
    train_loader = DataLoader(train, shuffle=True, drop_last=imagenet,
                              persistent_workers=persistent_workers and imagenet and workers > 0, **options)
    return train_loader, DataLoader(val, **options), DataLoader(test, **options)
