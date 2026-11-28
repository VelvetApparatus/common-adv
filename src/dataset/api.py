from dataclasses import replace

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from src.config.dataset import DatasetConfig, DatasetSplitConfig


def get_dataset(
        cfg: DatasetConfig
) -> Dataset:
    if cfg.download and not cfg.root_dir:
        raise ValueError("root_dir should be provided with download=True")

    if cfg.name == "cifar10":
        transform_list = []
        if cfg.train and cfg.augment:
            transform_list.extend(
                [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
            )
        # Keep batches in raw [0, 1] pixel space. The model wrapper applies
        # CIFAR-10 normalization so attacks can add/project delta in pixel units.
        transform_list.append(transforms.ToTensor())

        return datasets.CIFAR10(
            root=cfg.root_dir,
            train=cfg.train,
            transform=transforms.Compose(transform_list),
            download=cfg.download,
        )

    else:
        raise ValueError(f"Unknown dataset: {cfg.name}")


def split_train_eval_dataset(
        dataset: Dataset,
        split_cfg: DatasetSplitConfig,
        eval_dataset: Dataset = None,
):
    dataset_size = len(dataset)
    if eval_dataset is not None and len(eval_dataset) != dataset_size:
        raise ValueError("dataset and eval_dataset must have the same length")

    if split_cfg.eval_size is not None:
        eval_size = split_cfg.eval_size
    else:
        eval_size = int(dataset_size * split_cfg.eval_ratio)

    if eval_size <= 0:
        raise ValueError(f"eval_size must be positive, got {eval_size}")

    if eval_size >= dataset_size:
        raise ValueError(
            f"eval_size must be smaller than dataset size: "
            f"eval_size={eval_size}, dataset_size={dataset_size}"
        )

    train_size = dataset_size - eval_size

    if split_cfg.shuffle:
        generator = torch.Generator().manual_seed(split_cfg.seed)
        indices = torch.randperm(dataset_size, generator=generator).tolist()
    else:
        indices = list(range(dataset_size))

    train_indices = indices[:train_size]
    eval_indices = indices[train_size:]
    eval_source = eval_dataset if eval_dataset is not None else dataset
    return Subset(dataset, train_indices), Subset(eval_source, eval_indices)


def build_train_eval_loaders(dataset_cfg, split_cfg):
    if split_cfg.enabled and not dataset_cfg.train:
        raise ValueError("train/eval split requires DatasetConfig(train=True)")

    full_train_dataset = get_dataset(dataset_cfg)

    if split_cfg.enabled:
        # Both views share the same sample indices but have distinct transforms.
        eval_cfg = replace(dataset_cfg, augment=False)
        full_eval_dataset = get_dataset(eval_cfg)
        train_dataset, eval_dataset = split_train_eval_dataset(
            dataset=full_train_dataset,
            split_cfg=split_cfg,
            eval_dataset=full_eval_dataset,
        )
    else:
        train_dataset = full_train_dataset
        eval_dataset = None

    if split_cfg.max_train_examples is not None:
        if split_cfg.max_train_examples <= 0:
            raise ValueError("max_train_examples must be positive when set")
        sample_count = min(split_cfg.max_train_examples, len(train_dataset))
        if sample_count < len(train_dataset):
            generator = torch.Generator().manual_seed(split_cfg.seed)
            indices = torch.randperm(len(train_dataset), generator=generator)[
                :sample_count
            ].tolist()
            train_dataset = Subset(train_dataset, indices)

    generator = torch.Generator().manual_seed(dataset_cfg.seed)
    loader_options = {
        "num_workers": dataset_cfg.num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if dataset_cfg.num_workers > 0:
        loader_options["persistent_workers"] = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=dataset_cfg.batch_size,
        shuffle=True,
        generator=generator,
        **loader_options,
    )

    eval_loader = None
    if eval_dataset is not None:
        eval_loader = DataLoader(
            eval_dataset,
            batch_size=dataset_cfg.batch_size,
            shuffle=False,
            **loader_options,
        )

    return train_loader, eval_loader, train_dataset, eval_dataset


def build_test_loader(dataset_cfg: DatasetConfig):
    """Build the official CIFAR-10 test loader with deterministic transforms."""
    test_cfg = replace(dataset_cfg, train=False, augment=False)
    dataset = get_dataset(test_cfg)
    loader = DataLoader(
        dataset,
        batch_size=test_cfg.batch_size,
        shuffle=False,
        num_workers=test_cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=test_cfg.num_workers > 0,
    )
    return loader, dataset
