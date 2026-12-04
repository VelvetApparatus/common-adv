from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .base import UniversalAttack, clamp_images, get_images, iterate_epochs, project_linf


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
        sampling: str = "shuffled",
        inner_step_size: float | None = None,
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
        if sampling not in {"shuffled", "independent"}:
            raise ValueError("sampling must be 'shuffled' or 'independent'")
        self.sampling = sampling
        self.inner_step_size = self.step_size if inner_step_size is None else float(inner_step_size)
        if self.step_size <= 0 or self.inner_step_size <= 0:
            raise ValueError("step sizes must be positive")

    def step(self, model, images, delta, *, generator):
        """One outer update; caller can persist delta and generator for resume.

        'shuffled' preserves the pilot algorithm. 'independent' samples a fresh
        subset on every inner step, as in the official non-momentum SGA code.
        """
        with torch.no_grad():
            clean_labels = model(images).argmax(dim=1)
        batches = []
        if self.sampling == "independent":
            size = min(self.microbatch_size, len(images))
            count = self.inner_epochs * len(images) // size
            for _ in range(count):
                batches.append(torch.randperm(len(images), generator=generator)[:size])
        else:
            for _ in range(self.inner_epochs):
                order = torch.randperm(len(images), generator=generator)
                batches.extend(order.split(self.microbatch_size))
        inner_delta = delta.detach()
        gradients, sizes, losses = [], [], []
        for indices in batches:
            indices = indices.to(images.device)
            delta_var = inner_delta.detach().requires_grad_(True)
            logits = model(clamp_images(images[indices] + delta_var))
            loss = F.cross_entropy(logits, clean_labels[indices], reduction="none").clamp(max=self.beta).mean()
            gradient = torch.autograd.grad(loss, delta_var)[0]
            gradients.append(gradient.detach())
            sizes.append(indices.numel())
            losses.append(loss.detach())
            inner_delta = project_linf(
                inner_delta + self.inner_step_size * gradient.sign(), self.epsilon,
            ).detach()
        stacked = torch.stack(gradients)
        weights = stacked.new_tensor(sizes)
        aggregated = (stacked * weights[:, None, None, None, None]).sum(dim=0) / weights.sum()
        updated = project_linf(delta + self.step_size * aggregated.sign(), self.epsilon).detach()
        return updated, {
            "outer_updates": 1, "inner_updates": len(gradients),
            "backward_passes": len(gradients), "gradient_images": sum(sizes),
            "loss": float((torch.stack(losses) * weights).sum().div(weights.sum()).item()),
            "gradient_l2": float(aggregated.norm().item()),
        }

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

        for batch in iterate_epochs(loader, self.epochs, "SGA"):
            images = get_images(batch, device)
            if delta is None:
                delta = torch.zeros_like(images[:1])
            delta, _ = self.step(model, images, delta, generator=generator)

        if delta is None:
            raise ValueError("Cannot fit a UAP on an empty loader")
        return delta
