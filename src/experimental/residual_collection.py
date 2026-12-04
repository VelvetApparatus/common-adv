"""Bounded-memory ordered forward passes for the residual experiment."""

import numpy as np
import torch

from src.experimental.activation_collector import (
    ResNet18ActivationCollector,
    state_dict_sha256,
)


def iter_residual_activations(model, loader, perturbations, *, layers, expected_labels):
    """Yield offset, labels, condition, clean and perturbed CPU activations.

    Clean inference runs once per batch. Only a single condition is yielded at
    a time, and only requested layers are exposed. The caller computes and
    stores shifts. Exhaust the generator for final model-state/count checks.
    """
    model.eval()
    before = state_dict_sha256(model)
    device = next(model.parameters()).device
    deltas = {}
    for name, value in perturbations.items():
        delta = value.detach().to(device=device, dtype=torch.float32)
        if delta.ndim != 4 or delta.shape[0] != 1 or not torch.isfinite(delta).all():
            raise ValueError(f"Invalid perturbation: {name}")
        deltas[name] = delta
    if not deltas:
        raise ValueError("At least one condition is required")
    offset = 0
    with ResNet18ActivationCollector(model) as collector:
        for images, labels in loader:
            end = offset + len(labels)
            if end > len(expected_labels) or not np.array_equal(
                labels.detach().cpu().numpy(), expected_labels[offset:end],
            ):
                raise ValueError(f"Image/label order mismatch: {offset}:{end}")
            images = images.to(device=device, dtype=torch.float32)
            if not torch.isfinite(images).all() or ((images < 0) | (images > 1)).any():
                raise ValueError("Expected finite raw images in [0,1]")
            clean_all = collector(images)
            clean = {layer: clean_all[layer] for layer in layers}
            del clean_all
            for name, delta in deltas.items():
                if images.shape[1:] != delta.shape[1:]:
                    raise ValueError(f"Image/perturbation shape mismatch: {name}")
                perturbed_all = collector((images + delta).clamp(0, 1))
                perturbed = {layer: perturbed_all[layer] for layer in layers}
                del perturbed_all
                yield offset, labels.detach().cpu(), name, clean, perturbed
            offset = end
    if offset != len(expected_labels):
        raise ValueError(f"Expected {len(expected_labels)} images, received {offset}")
    if state_dict_sha256(model) != before:
        raise RuntimeError("Model state changed during inference")
