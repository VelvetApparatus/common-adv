from dataclasses import dataclass
from typing import Optional


@dataclass
class DatasetConfig:
    name: str
    root_dir: str = "./data"
    train: bool = False
    augment: bool = False
    download: bool = True
    batch_size: int = 128
    num_workers: int = 0
    seed: int = 42


@dataclass
class DatasetSplitConfig:
    enabled: bool = False

    # Fraction of the original train dataset used for evaluation/validation.
    # Example: 0.1 means 90% train / 10% eval.
    eval_ratio: float = 0.1

    # Seed for deterministic train/eval split.
    seed: int = 42

    # Whether to shuffle indices before splitting.
    shuffle: bool = True

    # Optional hard limit for eval subset size.
    # Useful for fast experiments.
    eval_size: Optional[int] = None

    # Optional cap on training examples used to generate a perturbation.
    # The sample is selected deterministically from the training split.
    max_train_examples: Optional[int] = None


