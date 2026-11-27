from dataclasses import dataclass
from typing import Optional, Tuple


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2471, 0.2435, 0.2616)


@dataclass
class ModelConfig:
    name: str
    pretrained: bool = False
    weights_path: Optional[str] = None
    output_classes: Optional[int] = None
    input_size: Optional[int] = None
    normalize_input: bool = True
    input_mean: Tuple[float, float, float] = CIFAR10_MEAN
    input_std: Tuple[float, float, float] = CIFAR10_STD
