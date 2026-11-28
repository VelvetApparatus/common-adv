from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any, final

import torch
from torch import nn
from tqdm.auto import tqdm


def get_model_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        try:
            return next(model.buffers()).device
        except StopIteration:
            return torch.device("cpu")


def get_images(batch: Any, device: torch.device) -> torch.Tensor:
    """Accept a tensor batch or a standard (images, labels) DataLoader batch."""
    images = batch[0] if isinstance(batch, (tuple, list)) else batch
    if not torch.is_tensor(images) or images.ndim != 4:
        raise ValueError("A batch must contain images with shape [N, C, H, W]")
    return images.to(device=device, dtype=torch.float32)


def project_linf(delta: torch.Tensor, epsilon: float) -> torch.Tensor:
    return delta.clamp(min=-epsilon, max=epsilon)


def project_l2(delta: torch.Tensor, epsilon: float) -> torch.Tensor:
    norm = torch.linalg.vector_norm(delta.reshape(-1), ord=2)
    return delta * torch.clamp(epsilon / norm.clamp_min(1e-12), max=1.0)


def clamp_images(images: torch.Tensor) -> torch.Tensor:
    return (images).clamp(0.0, 1.0)


def iterate_epochs(loader: Iterable[Any], epochs: int, description: str):
    """Iterate over a loader with a single progress bar and ETA for all epochs."""
    try:
        total = len(loader) * epochs
    except TypeError:
        total = None

    with tqdm(total=total, desc=description, unit="batch", dynamic_ncols=True) as progress:
        for epoch in range(epochs):
            progress.set_postfix(epoch=f"{epoch + 1}/{epochs}", refresh=False)
            for batch in loader:
                yield batch
                progress.update()


class UniversalAttack(ABC):
    """Public attack interface; subclasses implement only the attack-specific step.

    ``fit`` returns one perturbation with shape [1, C, H, W]. It temporarily
    switches the model to evaluation mode and restores its previous mode.
    """

    @final
    def fit(
        self,
        model: nn.Module,
        loader: Iterable[Any] | None = None,
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        attack_device = torch.device(device) if device is not None else get_model_device(model)
        module_modes = [(module, module.training) for module in model.modules()]
        model.eval()
        try:
            return self._fit(model, loader, attack_device)
        finally:
            for module, was_training in module_modes:
                module.train(was_training)

    @abstractmethod
    def _fit(
        self,
        model: nn.Module,
        loader: Iterable[Any] | None,
        device: torch.device,
    ) -> torch.Tensor:
        raise NotImplementedError
