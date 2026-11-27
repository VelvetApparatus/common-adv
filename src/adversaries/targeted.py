from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .base import UniversalAttack, clamp_images, get_images, project_linf


class TargetedSPGD(UniversalAttack):
    """Targeted universal perturbation: one delta pushes inputs toward one class."""

    def __init__(
        self,
        target_class: int,
        epsilon: float = 8 / 255,
        step_size: float | None = None,
        epochs: int = 5,
    ):
        if target_class < 0:
            raise ValueError("target_class must be non-negative")
        if epsilon <= 0 or epochs <= 0:
            raise ValueError("epsilon and epochs must be positive")
        self.target_class = int(target_class)
        self.epsilon = float(epsilon)
        self.step_size = float(step_size) if step_size is not None else self.epsilon * 0.1
        self.epochs = int(epochs)

    def _fit(
        self,
        model: nn.Module,
        loader: Iterable[Any] | None,
        device: torch.device,
    ) -> torch.Tensor:
        if loader is None:
            raise ValueError("TargetedSPGD requires a data loader")
        delta = None

        for _ in range(self.epochs):
            for batch in loader:
                images = get_images(batch, device)
                if delta is None:
                    delta = torch.zeros_like(images[:1])

                delta_var = delta.detach().requires_grad_(True)
                logits = model(clamp_images(images + delta_var))
                if self.target_class >= logits.shape[1]:
                    raise ValueError(
                        f"target_class {self.target_class} outside model output range "
                        f"[0, {logits.shape[1] - 1}]"
                    )
                target_labels = torch.full(
                    (images.shape[0],), self.target_class, device=device, dtype=torch.long
                )
                loss = F.cross_entropy(logits, target_labels)
                gradient = torch.autograd.grad(loss, delta_var)[0]
                delta = project_linf(
                    delta - self.step_size * gradient.sign(), self.epsilon
                ).detach()

        if delta is None:
            raise ValueError("Cannot fit a UAP on an empty loader")
        return delta
