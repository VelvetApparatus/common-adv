from torch import nn
from torchvision import models


def _get_densenet121(num_classes: int = 10):
    model = models.densenet121(weights=None)
    model.features.conv0 = nn.Conv2d(
        3, 64, kernel_size=3, stride=1, padding=1, bias=False
    )
    # Keep pool0: this matches the CIFAR-10 checkpoint architecture.
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model


def build_densenet121_10(
    weights_path: str = None,
    device: str = "cpu",
    pretrained: bool = False,
    num_classes: int = 10,
):
    model = _get_densenet121(num_classes=num_classes)
    if not pretrained:
        return model

    from .checkpoints import load_checkpoint

    return load_checkpoint(model, weights_path, device=device)
