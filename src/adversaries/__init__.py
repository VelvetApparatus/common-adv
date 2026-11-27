"""Universal adversarial perturbation baselines."""

from .deepfool_uap import DeepFoolUAP
from .fff import FastFeatureFool
from .sga import SGA
from .spgd import SPGD
from .targeted import TargetedSPGD

__all__ = ["DeepFoolUAP", "FastFeatureFool", "SPGD", "SGA", "TargetedSPGD"]
