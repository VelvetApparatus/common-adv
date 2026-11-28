"""Fast Feature Fool: data-independent universal perturbation generation."""

from collections.abc import Iterable
from typing import Any

import torch
from torch import nn
from tqdm.auto import trange

from .base import UniversalAttack, project_linf


class FastFeatureFool(UniversalAttack):
    """Generate a UAP by maximizing activations without image data.

    The optimization input is the perturbation itself. Hooks collect the mean
    outputs of the model's ReLU layers, and the objective maximizes their
    product while keeping the perturbation inside an L-infinity ball.

    Args:
        epsilon: Maximum absolute value of a perturbation pixel.
        iterations: Number of optimization steps.
        learning_rate: Adam learning rate for the perturbation.
        input_shape: ``(channels, height, width)`` expected by the model.
        seed: Seed used to initialize the perturbation.
    """

    def __init__(
        self,
        epsilon: float = 10 / 255,
        iterations: int = 10_000,
        learning_rate: float = 0.1,
        input_shape: tuple[int, int, int] = (3, 32, 32),
        seed: int = 42,
    ) -> None:
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        if iterations <= 0:
            raise ValueError("iterations must be positive")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if len(input_shape) != 3 or any(size <= 0 for size in input_shape):
            raise ValueError("input_shape must contain positive (C, H, W) dimensions")

        self.epsilon = float(epsilon)
        self.iterations = int(iterations)
        self.learning_rate = float(learning_rate)
        self.input_shape = input_shape
        self.seed = int(seed)

    def _fit(
        self,
        model: nn.Module,
        loader: Iterable[Any] | None,
        device: torch.device,
    ) -> torch.Tensor:
        if loader is not None:
            raise ValueError(
                "FastFeatureFool is data-free; call fit(model) without a data loader"
            )

        relu_layers = [
            module for module in model.modules() if isinstance(module, nn.ReLU)
        ]
        if not relu_layers:
            raise ValueError(
                "FastFeatureFool needs at least one nn.ReLU layer in the model"
            )

        activations: list[torch.Tensor] = []

        def capture_activation(_module, _inputs, output):
            if torch.is_tensor(output):
                activations.append(output)

        hooks = [
            layer.register_forward_hook(capture_activation) for layer in relu_layers
        ]
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        perturbation = torch.empty((1, *self.input_shape), dtype=torch.float32)
        perturbation.uniform_(-self.epsilon, self.epsilon, generator=generator)
        perturbation = nn.Parameter(perturbation.to(device))
        optimizer = torch.optim.Adam([perturbation], lr=self.learning_rate)

        try:
            for _ in trange(
                self.iterations,
                desc="FastFeatureFool",
                unit="step",
                dynamic_ncols=True,
            ):
                activations.clear()
                optimizer.zero_grad(set_to_none=True)
                model(perturbation)

                if not activations:
                    raise RuntimeError("Could not capture activations from any ReLU layer")

                # -log(product(mean activation)) is the FFF objective; minimizing
                # it with Adam maximizes feature activations at all selected layers.
                layer_means = torch.stack(
                    [activation.mean() for activation in activations]
                )
                loss = -torch.log(layer_means.clamp_min(1e-12)).sum()
                perturbation.grad = torch.autograd.grad(loss, perturbation)[0]
                optimizer.step()
                with torch.no_grad():
                    perturbation.copy_(project_linf(perturbation, self.epsilon))
        finally:
            for hook in hooks:
                hook.remove()

        return perturbation.detach()
