from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .base import UniversalAttack, clamp_images, get_images, project_linf


class SPGD(UniversalAttack):
    """Untargeted stochastic projected-gradient UAP (L-infinity).

    Clean model predictions are used as pseudo-labels. The attack maximizes
    clipped cross-entropy on ``clamp(x + delta, 0, 1)``.
    """

    def __init__(
        self,
        epsilon: float = 8 / 255,
        step_size: float | None = None,
        epochs: int = 5,
        beta: float = 9.0,
    ):
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        self.epsilon = float(epsilon)
        self.step_size = float(step_size) if step_size is not None else self.epsilon * 0.1
        self.epochs = int(epochs)
        self.beta = float(beta)

    def _fit(
        self,
        model: nn.Module,
        loader: Iterable[Any] | None,
        device: torch.device,
    ) -> torch.Tensor:
        if loader is None:
            raise ValueError("SPGD requires a data loader")
        delta = None

        for _ in range(self.epochs):
            for batch in loader:
                images = get_images(batch, device)
                if delta is None:
                    delta = torch.zeros_like(images[:1])

                with torch.no_grad():
                    clean_labels = model(images).argmax(dim=1)

                delta_var = delta.detach().requires_grad_(True)
                logits = model(clamp_images(images + delta_var))
                per_example_loss = F.cross_entropy(logits, clean_labels, reduction="none")
                loss = per_example_loss.clamp(max=self.beta).mean()
                gradient = torch.autograd.grad(loss, delta_var)[0]
                delta = project_linf(
                    delta + self.step_size * gradient.sign(), self.epsilon
                ).detach()

        if delta is None:
            raise ValueError("Cannot fit a UAP on an empty loader")
        return delta
