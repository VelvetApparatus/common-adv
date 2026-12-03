"""Utilities for input-gradient alignment diagnostics."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def make_noise_masks(
    count: int,
    shape: tuple[int, ...],
    epsilon: float,
    *,
    p: float = float("inf"),
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Create reproducible random control masks inside an Lp ball.

    For L-infinity, entries are sampled uniformly from ``[-epsilon, epsilon]``.
    For finite p, Gaussian directions are normalized to the Lp sphere.
    These are random controls, not adversarially optimized UAPs.
    """
    if count <= 0:
        raise ValueError("count must be positive")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if p < 1:
        raise ValueError("p must be at least 1")

    generator = torch.Generator(device="cpu").manual_seed(seed)
    if p == float("inf"):
        samples = (2 * torch.rand((count, *shape), generator=generator) - 1) * epsilon
    else:
        samples = torch.randn((count, *shape), generator=generator)
        flat = samples.flatten(start_dim=1)
        norms = torch.linalg.vector_norm(flat, ord=p, dim=1).clamp_min(1e-12)
        samples = samples * (epsilon / norms).view(count, *([1] * len(shape)))
    return samples.to(device=device, dtype=torch.float32)


def collect_input_gradients(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    perturbation: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-image loss gradients, losses, and predictions.

    The model is expected to accept raw images in ``[0, 1]``. Gradients are
    taken with respect to each image at ``clamp(image + perturbation)``. Since
    the model is in eval mode, summing per-example losses does not couple the
    gradients across examples in a batch.
    """
    if images.ndim != 4:
        raise ValueError(f"images must have shape [N,C,H,W], got {tuple(images.shape)}")
    if labels.ndim != 1 or labels.shape[0] != images.shape[0]:
        raise ValueError("labels must have shape [N] matching images")

    model.eval()
    source = images.detach().requires_grad_(True)
    if perturbation is None:
        perturbed = source
    else:
        perturbed = (source + perturbation).clamp(0.0, 1.0)

    logits = model(perturbed)
    losses = F.cross_entropy(logits, labels, reduction="none")
    gradients = torch.autograd.grad(losses.sum(), source, retain_graph=False)[0]
    return gradients.detach(), losses.detach(), logits.detach().argmax(dim=1)


def alignment_ratio(gradients: torch.Tensor, eps: float = 1e-12) -> float:
    """Measure directional agreement: ||sum_i g_i|| / sum_i ||g_i||."""
    if gradients.ndim < 2:
        raise ValueError("gradients must have a batch dimension and feature dimensions")
    flattened = gradients.detach().reshape(gradients.shape[0], -1).float()
    if flattened.shape[0] == 0:
        raise ValueError("cannot measure alignment for an empty collection")
    denominator = torch.linalg.vector_norm(flattened, dim=1).sum()
    return alignment_ratio_from_sums(flattened.sum(dim=0), denominator, eps=eps)


def alignment_ratio_from_sums(
    sum_vectors: torch.Tensor,
    sum_vector_norms: torch.Tensor | float,
    eps: float = 1e-12,
) -> float:
    """Compute alignment from streaming accumulators without retaining vectors."""
    denominator = torch.as_tensor(
        sum_vector_norms, dtype=torch.float64, device="cpu"
    )
    if denominator.item() <= eps:
        return 0.0
    numerator = torch.linalg.vector_norm(
        torch.as_tensor(sum_vectors, dtype=torch.float64, device="cpu").reshape(-1)
    )
    return float((numerator / denominator).item())


def directional_alignment_from_sum(
    sum_unit_vectors: torch.Tensor,
    valid_count: int,
    eps: float = 1e-12,
) -> float:
    """Compute mean unit-vector alignment from a streaming sum.

    ``valid_count`` should exclude zero or near-zero vectors, whose direction
    is undefined.
    """
    if valid_count <= 0:
        return 0.0
    numerator = torch.linalg.vector_norm(
        torch.as_tensor(sum_unit_vectors, dtype=torch.float64, device="cpu").reshape(-1)
    )
    return float((numerator / max(valid_count, 1)).item())


def directional_alignment_ratio(gradients: torch.Tensor, eps: float = 1e-12) -> float:
    """Alignment after normalizing each example's gradient to unit length."""
    if gradients.ndim < 2:
        raise ValueError("gradients must have a batch dimension and feature dimensions")
    flattened = gradients.detach().reshape(gradients.shape[0], -1).float()
    normalized = torch.nn.functional.normalize(flattened, p=2, dim=1, eps=eps)
    return alignment_ratio(normalized, eps=eps)
