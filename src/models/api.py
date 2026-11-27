import torch
from torch import nn

from src.config.models import ModelConfig

from .densenet import build_densenet121_10
from .resnet import build_resnet_18_10


class NormalizedClassifier(nn.Module):
    """Classifier accepting raw float images in [0, 1]."""

    def __init__(self, classifier, mean, std):
        super().__init__()
        self.classifier = classifier
        self.register_buffer(
            "mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        )

    def forward(self, images):
        return self.classifier((images - self.mean) / self.std)


def get_model(cfg: ModelConfig, device: str):
    if cfg.name == "resnet18_10":
        model = build_resnet_18_10(
            weights_path=cfg.weights_path,
            device=device,
            pretrained=cfg.pretrained,
            num_classes=cfg.output_classes or 10,
        )
    elif cfg.name == "densenet121_10":
        model = build_densenet121_10(
            weights_path=cfg.weights_path,
            device=device,
            pretrained=cfg.pretrained,
            num_classes=cfg.output_classes or 10,
        )
    else:
        raise ValueError(f"Unknown model: {cfg.name}")

    if cfg.normalize_input:
        model = NormalizedClassifier(model, cfg.input_mean, cfg.input_std)

    return model.to(device).eval()
