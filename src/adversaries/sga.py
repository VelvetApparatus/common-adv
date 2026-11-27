from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .base import UniversalAttack, clamp_images, get_images, project_linf


class SGA(UniversalAttack):
    """Stochastic Gradient Aggregation UAP with the SPGD clipped-CE loss.

    Args:
        epsilon: Maximum absolute value of each perturbation pixel (L-infinity).
        step_size: Update size. Defaults to ``0.1 * epsilon``.
        epochs: Number of passes over the loader.
        beta: Upper clip for each example's cross-entropy loss.
        inner_epochs: Number of shuffled gradient-aggregation rounds per batch.
        microbatch_size: Number of images used to estimate each inner gradient.
        seed: Seed for the CPU random generator used to shuffle batch indices.
    """

    def __init__(
        self,
        epsilon: float = 8 / 255,
        step_size: float | None = None,
        epochs: int = 5,
        beta: float = 9.0,
        inner_epochs: int = 4,
        microbatch_size: int = 10,
        seed: int = 42,
    ):
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        if epochs <= 0 or inner_epochs <= 0 or microbatch_size <= 0:
            raise ValueError("epochs, inner_epochs, and microbatch_size must be positive")
        self.epsilon = float(epsilon)
        self.step_size = float(step_size) if step_size is not None else self.epsilon * 0.1
        self.epochs = int(epochs)
        self.beta = float(beta)
        self.inner_epochs = int(inner_epochs)
        self.microbatch_size = int(microbatch_size)
        self.seed = int(seed)

    def _fit(
        self,
        model: nn.Module,
        loader: Iterable[Any] | None,
        device: torch.device,
    ) -> torch.Tensor:
        if loader is None:
            raise ValueError("SGA requires a data loader")
        delta = None
        # randperm runs on CPU with this generator; the resulting indices are
        # moved to the model device before indexing the image batch.
        generator = torch.Generator(device="cpu").manual_seed(self.seed)

        for _ in range(self.epochs):
            for batch in loader:
                images = get_images(batch, device)
                if delta is None:
                    delta = torch.zeros_like(images[:1])
                with torch.no_grad():
                    clean_labels = model(images).argmax(dim=1)

                inner_delta = delta.detach()
                inner_gradients = []
                inner_batch_sizes = []
                for _ in range(self.inner_epochs):
                    order = torch.randperm(images.shape[0], generator=generator)
                    for indices in order.split(self.microbatch_size):
                        indices = indices.to(device)
                        delta_var = inner_delta.detach().requires_grad_(True)
                        logits = model(
                            clamp_images(images[indices] + delta_var)
                        )
                        per_example_loss = F.cross_entropy(
                            logits, clean_labels[indices], reduction="none"
                        )
                        loss = per_example_loss.clamp(max=self.beta).mean()
                        gradient = torch.autograd.grad(loss, delta_var)[0]
                        inner_gradients.append(gradient.detach())
                        inner_batch_sizes.append(indices.numel())
                        # The sign update normalizes coordinate-wise step size;
                        # it does not prevent an exactly zero gradient. SGA's
                        # aggregation averages gradients from multiple
                        # microbatches before taking this sign for the outer step.
                        inner_delta = project_linf(
                            inner_delta + self.step_size * gradient.sign(),
                            self.epsilon,
                        ).detach()

                if inner_gradients:
                    gradients = torch.stack(inner_gradients)
                    weights = gradients.new_tensor(inner_batch_sizes)
                    aggregated_gradient = (
                        gradients * weights[:, None, None, None, None]
                    ).sum(dim=0) / weights.sum()
                    delta = project_linf(
                        delta + self.step_size * aggregated_gradient.sign(),
                        self.epsilon,
                    ).detach()

        if delta is None:
            raise ValueError("Cannot fit a UAP on an empty loader")
        return delta
