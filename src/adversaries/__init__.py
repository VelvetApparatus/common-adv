"""Universal adversarial perturbation baselines."""

from .deepfool_uap import DeepFoolUAP
from .fff import FastFeatureFool
from .random_uap import RandomUAP
from .sga import SGA
from .spgd import SPGD
from .targeted import TargetedSPGD

__all__ = [
    "DeepFoolUAP",
    "FastFeatureFool",
    "RandomUAP",
    "SPGD",
    "SGA",
    "TargetedSPGD",
]
