"""Train one UAP baseline from YAML and evaluate it on configured models."""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from tqdm.auto import tqdm

from src.adversaries import (
    DeepFoolUAP,
    FastFeatureFool,
    RandomUAP,
    SGA,
    SPGD,
    TargetedSPGD,
    save_uap,
)
from src.config.dataset import DatasetConfig, DatasetSplitConfig
from src.config.models import ModelConfig
from src.dataset.api import build_test_loader, build_train_eval_loaders
from src.models.api import get_model
from src.storage.minio import ensure_local_checkpoints


ATTACKS = {
    "deepfool_uap": DeepFoolUAP,
    "fff": FastFeatureFool,
    "random_uap": RandomUAP,
    "sga": SGA,
    "spgd": SPGD,
    "targeted_spgd": TargetedSPGD,
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    path = path.expanduser().resolve()
    seen = set() if seen is None else seen
    if path in seen:
        raise ValueError(f"Circular YAML config inheritance involving {path}")
    seen.add(path)

    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Top-level YAML config must be a mapping: {path}")

    extends = config.pop("extends", None)
    if extends is None:
        return config
    parent = load_config(path.parent / extends, seen)
    return _deep_merge(parent, config)


def get_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_weights(config: dict[str, Any], model_names: list[str]) -> None:
    models = config["models"]
    missing = []
    for model_name in model_names:
        if model_name not in models:
            raise ValueError(f"Model {model_name!r} is missing from config.models")
        model_cfg = models[model_name]
        if model_cfg.get("pretrained", False):
            weights_path = Path(model_cfg.get("weights_path", "")).expanduser()
            if not weights_path.is_file():
                missing.append(str(weights_path))
    if missing:
        paths = "\n  - ".join(missing)
        raise FileNotFoundError(
            "Required pretrained checkpoints are missing. Place them at:\n"
            f"  - {paths}\n"
            "See README.md for the expected CIFAR-10 checkpoints."
        )


def evaluate_attack(model, loader, delta, device, target_class=None):
    model.eval()
    total = clean_correct = adversarial_correct = eligible = successes = 0
    prediction_changes = 0

    with torch.inference_mode():
        for images, labels in tqdm(
            loader, desc="Evaluating attack", unit="batch", leave=False
        ):
            images = images.to(device)
            labels = labels.to(device)
            clean_predictions = model(images).argmax(dim=1)
            adversarial_predictions = model((images + delta).clamp(0.0, 1.0)).argmax(
                dim=1
            )
            clean_mask = clean_predictions.eq(labels)

            total += labels.numel()
            prediction_changes += int(adversarial_predictions.ne(clean_predictions).sum().item())
            clean_correct += int(clean_mask.sum().item())
            adversarial_correct += int(adversarial_predictions.eq(labels).sum().item())

            if target_class is None:
                eligible_mask = clean_mask
                success_mask = eligible_mask & adversarial_predictions.ne(labels)
            else:
                eligible_mask = clean_mask & labels.ne(target_class)
                success_mask = eligible_mask & adversarial_predictions.eq(target_class)

            eligible += int(eligible_mask.sum().item())
            successes += int(success_mask.sum().item())

    if total == 0:
        raise ValueError("Cannot evaluate an empty test loader")

    result = {
        "clean_accuracy": clean_correct / total,
        "adversarial_accuracy": adversarial_correct / total,
        "eligible_examples": eligible,
        "successful_examples": successes,
        "attack_success_rate": successes / eligible if eligible else None,
        "fooling_rate": prediction_changes / total,
    }
    if target_class is not None:
        result["target_class"] = target_class
        result["targeted_asr"] = result["attack_success_rate"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Override output_root from YAML for this run.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    required_keys = (
        "experiment_name",
        "seed",
        "device",
        "dataset",
        "models",
        "surrogate",
        "evaluation_models",
        "attack",
    )
    for required_key in required_keys:
        if required_key not in config:
            raise ValueError(f"Missing required config key: {required_key}")

    attack_cfg = config["attack"]
    attack_name = attack_cfg["name"]
    if attack_name not in ATTACKS:
        raise ValueError(
            f"Unknown attack {attack_name!r}; expected one of {sorted(ATTACKS)}"
        )

    model_names = list(dict.fromkeys([config["surrogate"], *config["evaluation_models"]]))
    checkpoint_paths = [
        Path(config["models"][name]["weights_path"]).expanduser()
        for name in model_names
        if config["models"][name].get("pretrained", False)
        and config["models"][name].get("weights_path")
    ]
    ensure_local_checkpoints(checkpoint_paths)
    validate_weights(config, model_names)

    set_seed(int(config["seed"]))
    device = get_device(config["device"])
    models = {
        name: get_model(ModelConfig(**config["models"][name]), device=device)
        for name in model_names
    }

    dataset_cfg = DatasetConfig(
        name=config["dataset"]["name"],
        root_dir=config["dataset"].get("root_dir", "./data"),
        train=False,
        augment=False,
        download=config["dataset"].get("download", True),
        batch_size=config["dataset"].get("batch_size", 128),
        num_workers=config["dataset"].get("num_workers", 0),
        seed=int(config["seed"]),
    )

    if attack_name in {"fff", "random_uap"}:
        train_loader = None
        train_examples = 0
    else:
        train_dataset_cfg = DatasetConfig(
            name=dataset_cfg.name,
            root_dir=dataset_cfg.root_dir,
            train=True,
            augment=config["dataset"].get("augment", False),
            download=dataset_cfg.download,
            batch_size=dataset_cfg.batch_size,
            num_workers=dataset_cfg.num_workers,
            seed=dataset_cfg.seed,
        )
        train_loader, _, train_dataset, _ = build_train_eval_loaders(
            train_dataset_cfg,
            DatasetSplitConfig(**config.get("split", {})),
        )
        train_examples = len(train_dataset)

    attack = ATTACKS[attack_name](**attack_cfg.get("params", {}))
    print(
        f"Training {attack_name} on {config['surrogate']} "
        f"with device={device}; data_free={attack_name in {'fff', 'random_uap'}}",
        flush=True,
    )
    delta = attack.fit(
        models[config["surrogate"]], loader=train_loader, device=device
    )

    # Load held-out data only after perturbation generation. In particular, FFF
    # completes its optimization without opening any CIFAR-10 split.
    test_loader, test_dataset = build_test_loader(dataset_cfg)
    target_class = getattr(attack, "target_class", None)
    metrics = {
        "experiment_name": config["experiment_name"],
        "attack": attack_name,
        "surrogate": config["surrogate"],
        "device": str(device),
        "training_examples": train_examples,
        "test_examples": len(test_dataset),
        "delta_shape": list(delta.shape),
        "delta_linf": float(delta.detach().abs().max().item()),
        "delta_l2": float(torch.linalg.vector_norm(delta.detach(), ord=2).item()),
        "models": {
            name: evaluate_attack(
                models[name], test_loader, delta, device, target_class=target_class
            )
            for name in config["evaluation_models"]
        },
    }

    output_root = args.output_root or Path(
        config.get("output_root", "./outputs/baselines")
    )
    run_id = datetime.now().strftime("%Y%m%dT%H%M%S_%f")
    output_dir = output_root / config["experiment_name"] / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    save_uap(delta, output_dir / "perturbation.pt")
    with (output_dir / "config.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False, allow_unicode=True)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2, ensure_ascii=False)

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Saved run artifacts to {output_dir}")


if __name__ == "__main__":
    main()
