import argparse
import json

import torch

from src.config.dataset import DatasetConfig
from src.config.models import ModelConfig
from src.dataset.api import build_test_loader
from src.models.api import get_model
from src.models.evaluation import evaluate_clean_accuracy


def get_device(requested):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser(
        description="Check clean accuracy of the CIFAR-10 research classifiers."
    )
    parser.add_argument("--data-dir", default="./data/CIFAR10")
    parser.add_argument("--resnet18-weights", required=True)
    parser.add_argument("--densenet121-weights", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    loader, dataset = build_test_loader(
        DatasetConfig(
            name="cifar10",
            root_dir=args.data_dir,
            train=False,
            download=True,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    )

    model_specs = {
        "resnet18_10": args.resnet18_weights,
        "densenet121_10": args.densenet121_weights,
    }
    results = {
        "dataset": "CIFAR-10 test",
        "num_examples": len(dataset),
        "device": str(device),
        "models": {},
    }

    for model_name, weights_path in model_specs.items():
        model = get_model(
            ModelConfig(
                name=model_name,
                pretrained=True,
                weights_path=weights_path,
                normalize_input=True,
            ),
            device=device,
        )
        results["models"][model_name] = evaluate_clean_accuracy(
            model, loader, device
        )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
