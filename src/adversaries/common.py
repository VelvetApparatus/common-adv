"""Shared helpers for adversarial perturbations."""

from pathlib import Path

import torch


def _validate_uap(uap: torch.Tensor, *, source: str) -> torch.Tensor:
    if not isinstance(uap, torch.Tensor):
        raise TypeError(f"{source} must contain a torch.Tensor, got {type(uap)!r}")
    if uap.ndim != 4 or uap.shape[0] != 1:
        raise ValueError(
            f"{source} must have shape [1, C, H, W], got {tuple(uap.shape)}"
        )
    if not torch.isfinite(uap).all():
        raise FloatingPointError(f"{source} contains NaN or Inf")
    return uap


def save_uap(uap: torch.Tensor, path: str | Path) -> Path:
    """Save a universal adversarial perturbation in the project format."""
    uap = _validate_uap(uap, source="uap")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(uap.detach().cpu(), path)
    return path


def load_uap(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> torch.Tensor:
    """Load and validate a UAP saved by :func:`save_uap`."""
    path = Path(path)
    uap = torch.load(path, map_location=map_location, weights_only=True)
    return _validate_uap(uap, source=f"UAP file {path}")


__all__ = ["load_uap", "save_uap"]
