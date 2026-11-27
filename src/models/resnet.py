from torch import nn
from torchvision import models


# =================== ResNet 18-10 ===================

def _get_resnet18(num_classes=10):
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    # Match the CIFAR-10 architecture used by the selected checkpoint source.
    # Its max-pooling layer is retained after the CIFAR-sized first convolution.
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_resnet_18_10(
    weights_path: str = None,
    device: str = "cpu",
    pretrained: bool = False,
    num_classes=10,
):
    if not pretrained:
        return _get_resnet18(num_classes=num_classes)
    from .checkpoints import load_checkpoint

    return load_checkpoint(
        _get_resnet18(num_classes=num_classes), weights_path, device=device
    )
