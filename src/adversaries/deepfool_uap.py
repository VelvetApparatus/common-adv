from collections.abc import Iterable
from typing import Any

import torch
from torch import nn
from tqdm.auto import tqdm

from .base import (
    UniversalAttack,
    clamp_images,
    get_images,
    project_l2,
)

_DIRECTION_NORM_SQ_EPS = 1e-20
_BOUNDARY_MARGIN = 1e-6


def _deepfool_delta(
    model: nn.Module,
    image: torch.Tensor,
    original_label: int | torch.Tensor,
    max_steps: int,
    overshoot: float,
) -> torch.Tensor:
    """Find a local L2 correction that crosses the current decision boundary."""
    current = image.detach().clone()
    original_label = int(original_label)

    for _ in range(max_steps):
        current = current.detach().requires_grad_(True)
        # DeepFool processes one image at a time, so remove the batch dimension.
        logits = model(current)[0]
        if int(logits.argmax().item()) != original_label:
            break

        original_logit = logits[original_label]
        # Keep the forward graph: gradients for all class logits are computed
        # from this same forward pass below.
        original_gradient = torch.autograd.grad(
            original_logit, current, retain_graph=True
        )[0]

        best_distance: float | None = None
        best_direction: torch.Tensor | None = None
        for class_id in range(logits.numel()):
            if class_id == original_label:
                continue

            class_gradient = torch.autograd.grad(
                logits[class_id], current, retain_graph=True
            )[0]
            direction = class_gradient - original_gradient
            direction_norm_sq = direction.square().sum()
            # Ignore effectively zero directions to avoid division by zero.
            if direction_norm_sq.item() <= _DIRECTION_NORM_SQ_EPS:
                continue

            logit_gap = logits[class_id] - original_logit
            distance = logit_gap.abs() / direction_norm_sq.sqrt()
            if best_distance is None or distance.item() < best_distance:
                best_distance = distance.item()
                best_direction = direction.detach()
                best_gap = logit_gap.detach()
                best_norm_sq = direction_norm_sq.detach()

        if best_direction is None:
            break

        # A tiny margin keeps the update just beyond the estimated boundary.
        correction = (
            best_gap.abs() + _BOUNDARY_MARGIN
        ) / best_norm_sq * best_direction
        current = clamp_images(current + (1.0 + overshoot) * correction).detach()

    return (current - image).detach()


class DeepFoolUAP(UniversalAttack):
    """Classical sequential UAP using local DeepFool corrections and an L2 ball."""

    def __init__(
        self,
        epsilon: float,
        passes: int = 5,
        deepfool_steps: int = 10,
        overshoot: float = 0.02,
    ):
        if epsilon <= 0 or passes <= 0 or deepfool_steps <= 0:
            raise ValueError("epsilon, passes, and deepfool_steps must be positive")
        if overshoot < 0:
            raise ValueError("overshoot must be non-negative")
        self.epsilon = float(epsilon)
        self.passes = int(passes)
        self.deepfool_steps = int(deepfool_steps)
        self.overshoot = float(overshoot)

    def _fit(
        self,
        model: nn.Module,
        loader: Iterable[Any] | None,
        device: torch.device,
    ) -> torch.Tensor:
        if loader is None:
            raise ValueError("DeepFoolUAP requires a data loader")
        delta = None

        try:
            total_images = len(loader.dataset) * self.passes
        except AttributeError:
            total_images = None

        with tqdm(
            total=total_images,
            desc="DeepFool UAP",
            unit="image",
            dynamic_ncols=True,
        ) as progress:
            for _ in range(self.passes):
                for batch in loader:
                    images = get_images(batch, device)
                    if delta is None:
                        delta = torch.zeros_like(images[:1])

                    with torch.no_grad():
                        clean_labels = model(images).argmax(dim=1)

                    for image, original_label in zip(images, clean_labels):
                        current_image = image.unsqueeze(0)
                        adversarial_image = clamp_images(current_image + delta)
                        with torch.no_grad():
                            already_fooled = (
                                model(adversarial_image).argmax(dim=1)[0]
                                != original_label
                            )
                        if not already_fooled:
                            correction = _deepfool_delta(
                                model,
                                adversarial_image,
                                original_label,
                                self.deepfool_steps,
                                self.overshoot,
                            )
                            delta = project_l2(
                                delta + correction, self.epsilon
                            ).detach()
                        progress.update(1)

        if delta is None:
            raise ValueError("Cannot fit a UAP on an empty loader")
        return delta
