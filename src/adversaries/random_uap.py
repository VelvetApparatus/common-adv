"""Fixed random universal perturbation for sanity-check comparisons."""

import torch

from .base import UniversalAttack


class RandomUAP(UniversalAttack):
    """Create one random-sign perturbation shared by all input images."""

    def __init__(
        self,
        epsilon: float = 8 / 255,
        input_shape: tuple[int, int, int] = (3, 32, 32),
        seed: int = 42,
    ) -> None:
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        if len(input_shape) != 3 or any(size <= 0 for size in input_shape):
            raise ValueError("input_shape must contain three positive dimensions")
        self.epsilon = float(epsilon)
        self.input_shape = tuple(input_shape)
        self.seed = int(seed)

    def _fit(self, model, loader, device: torch.device) -> torch.Tensor:
        # Generate on CPU for deterministic results across CPU, CUDA, and MPS.
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        signs = torch.randint(
            0,
            2,
            (1, *self.input_shape),
            generator=generator,
            device="cpu",
            dtype=torch.int8,
        )
        signs = signs.to(torch.float32).mul_(2).sub_(1)
        return (self.epsilon * signs).to(device)
