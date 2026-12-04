"""Resumable, compute-matched SGA/SPGD ablation using existing attack steps.

Actions: prepare, smoke, freeze, train, evaluate. Test data is opened ONLY by
evaluate, after training budgets and hyperparameters have been frozen.
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path
import signal
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm
import yaml

from scripts.run_experiment import get_device, load_config, set_seed
from src.adversaries import SGA, SPGD
from src.adversaries.common import load_uap, save_uap
from src.adversaries.evaluation import evaluate_uap, perturbation_norms
from src.config.dataset import DatasetConfig
from src.config.models import ModelConfig
from src.dataset.api import get_dataset
from src.dataset.uap_ablation import prepare_indices
from src.experimental.activation_collector import state_dict_sha256
from src.models.api import get_model


ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_digest():
    value = hashlib.sha256()
    paths = sorted((ROOT / "src").rglob("*.py"))
    paths += [Path(__file__), ROOT / "scripts/run_experiment.py"]
    for path in paths:
        value.update(str(path.relative_to(ROOT)).encode())
        value.update(path.read_bytes())
    return value.hexdigest()


def protocol(config):
    configs = ROOT / "configs/ablation"
    return {
        "seed": config["seed"], "dataset": config["dataset"],
        "model": config["models"][config["surrogate"]], "ablation": config["ablation"],
        "sga": load_config(configs / "sga_5k.yaml")["attack"],
        "spgd": load_config(configs / "spgd_5k.yaml")["attack"],
        "source_digest": source_digest(),
        "weights_sha256": hashlib.sha256((ROOT / config["models"][config["surrogate"]]["weights_path"]).read_bytes()).hexdigest(),
    }


def loader_for(dataset, indices, batch_size):
    return DataLoader(Subset(dataset, np.asarray(indices).tolist()), batch_size=batch_size, shuffle=False, num_workers=0)


def summary_files(summary_root, run_dir):
    """Deduplicate references to the same run through relative/absolute paths."""
    return sorted(
        {path.resolve() for path in Path(summary_root).glob("*/*/summary.csv")}
        | {(Path(run_dir) / "summary.csv").resolve()}
    )


def run_training(config, args, dataset, indices, root):
    name = config["experiment_name"]
    size = int(config["train_size"])
    method = config["attack"]["name"]
    device = get_device(args.device or config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    recipe = protocol(config)
    if config["attack"] != recipe[method]:
        raise ValueError("Per-run attack parameters differ from the shared ablation protocol")
    if args.action == "train":
        frozen = json.loads((root / "protocol_frozen.json").read_text())
        if frozen["protocol_hash"] != digest(recipe):
            raise ValueError("Training protocol/source changed since freeze")
        if device.type == "cuda" and frozen["smoke_device"] != "cuda":
            raise ValueError("Run a CUDA smoke test before freezing the GPU protocol")
    run_dir = args.resume or args.run_dir or root / name / time.strftime("%Y%m%dT%H%M%S")
    run_dir = Path(run_dir)
    if not args.resume:
        run_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
        logging.FileHandler(run_dir / "training.log"), logging.StreamHandler(),
    ], force=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    train_indices = indices[f"train_{size}"]
    validation_indices = indices["validation"]
    monitor_indices = np.concatenate([
        train_indices[np.flatnonzero(np.asarray(dataset.targets)[train_indices] == c)[:100]] for c in range(10)
    ])
    for filename, values in (("train_indices", train_indices), ("validation_indices", validation_indices), ("train_monitor_indices", monitor_indices)):
        np.save(run_dir / f"{filename}.npy", values)
    validation = loader_for(dataset, validation_indices, 500)
    train_monitor = loader_for(dataset, monitor_indices, 500)
    model_config = dict(config["models"][config["surrogate"]])
    model_config["weights_path"] = str((ROOT / model_config["weights_path"]).resolve())
    model = get_model(ModelConfig(**model_config), device=str(device)).eval()
    model.requires_grad_(False)
    before = state_dict_sha256(model)
    attack = {"sga": SGA, "spgd": SPGD}[method](**config["attack"]["params"])
    outer_batch = int(config["dataset"]["batch_size"])
    inner_generator = torch.Generator(device="cpu").manual_seed(int(config["seed"]))
    sampler = torch.Generator(device="cpu").manual_seed(int(config["seed"]))
    images_per_update = (attack.inner_epochs * outer_batch // attack.microbatch_size * attack.microbatch_size) if method == "sga" else outer_batch
    budget = int(config["ablation"]["max_gradient_images"])
    fixed_budget = int(config["ablation"]["fixed_gradient_images"])
    interval = int(config["ablation"]["eval_every_gradient_images"])
    smoke = args.action == "smoke"
    if smoke:
        budget = fixed_budget = images_per_update * args.smoke_updates
        interval = images_per_update
        validation = loader_for(dataset, validation_indices[:100], 100)
        train_monitor = loader_for(dataset, monitor_indices[:100], 100)
    if len(train_indices) % outer_batch or fixed_budget % images_per_update or budget % images_per_update:
        raise ValueError("Require complete outer batches and exact fixed/extended gradient-image budgets")
    state = {
        "delta": torch.zeros(1, 3, 32, 32), "order": torch.randperm(size, generator=sampler),
        "position": 0, "epoch": 0, "outer_updates": 0, "inner_updates": 0,
        "backward_passes": 0, "gradient_images": 0, "outer_images": 0,
        "training_seconds": 0.0, "active_seconds": 0.0, "best_validation_fr": -1.0,
        "history": [], "config_hash": digest(config), "protocol_hash": digest(recipe),
        "model_hash": before, "smoke": smoke, "nonzero_gradients": 0,
    }
    if args.resume:
        saved = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
        if saved["config_hash"] != digest(config) or saved["protocol_hash"] != digest(recipe) or saved["smoke"] != smoke:
            raise ValueError("Resume protocol/config mismatch")
        state = saved
        sampler.set_state(state["sampler_rng"])
        inner_generator.set_state(state["inner_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    delta = state["delta"].to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    active_before = state["active_seconds"]
    metadata = {
        "experiment": name, "method": method, "train_size": size, "seed": config["seed"],
        "dataset": "CIFAR-10 train", "model": config["surrogate"], "model_weights_sha256": recipe["weights_sha256"],
        "model_state_sha256": before, "source_digest": recipe["source_digest"],
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "fixed_gradient_images": fixed_budget, "max_gradient_images": budget,
        "epsilon": attack.epsilon, "initialization": "zero", "loss": "clipped CE, clean pseudo-labels",
        "validation_overlap": size == 50000, "best_selection": "last_budget_only" if size == 50000 else "validation_FR",
        "test_is_independent_holdout": False, "smoke": smoke,
    }

    def save():
        state["delta"] = delta.detach().cpu()
        state["sampler_rng"] = sampler.get_state()
        state["inner_rng"] = inner_generator.get_state()
        state["torch_rng"] = torch.get_rng_state()
        state["cuda_rng"] = torch.cuda.get_rng_state_all() if device.type == "cuda" else []
        state["active_seconds"] = active_before + time.monotonic() - started
        # Replace only this run's generated checkpoint; old experiments are untouched.
        temporary = run_dir / "checkpoint.pending.pt"
        torch.save(state, temporary)
        temporary.replace(run_dir / "checkpoint.pt")
        save_uap(delta, run_dir / "perturbation.pt")
        if size == 50000:
            save_uap(delta, run_dir / "best_perturbation.pt")
        pd.DataFrame(state["history"]).to_csv(run_dir / "training_history.csv", index=False)
        metadata.update({key: state[key] for key in (
            "outer_updates", "inner_updates", "backward_passes", "gradient_images", "outer_images",
            "training_seconds", "active_seconds", "best_validation_fr",
        )})
        metadata.update(epochs=state["outer_images"] / size,
                        gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                        complete=state["gradient_images"] == budget, norms=perturbation_norms(delta))
        (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    stop_requested = False

    def interrupted(_signum, _frame):
        # Finish the current outer update before saving delta/RNG/counters.
        nonlocal stop_requested
        stop_requested = True

    previous_sigterm = signal.signal(signal.SIGTERM, interrupted)
    previous_sigint = signal.signal(signal.SIGINT, interrupted)
    next_evaluation = (state["gradient_images"] // interval + 1) * interval
    loss_sum = 0.0
    loss_images = 0
    try:
        with tqdm(total=budget, initial=state["gradient_images"], desc=name, unit="grad-img", dynamic_ncols=True) as progress:
            while state["gradient_images"] < budget and not stop_requested:
                step_started = time.monotonic()
                if state["position"] == size:
                    state["epoch"] += 1
                    state["position"] = 0
                    state["order"] = torch.randperm(size, generator=sampler)
                positions = state["order"][state["position"]:state["position"] + outer_batch].numpy()
                images = torch.stack([dataset[int(i)][0] for i in train_indices[positions]]).to(device)
                old_delta = delta
                delta, stats = attack.step(model, images, delta, generator=inner_generator)
                if not torch.isfinite(delta).all() or float(delta.abs().max()) > attack.epsilon + 1e-7:
                    raise FloatingPointError("Invalid perturbation or epsilon violation")
                if smoke and stats["gradient_l2"] > 0:
                    assert not torch.equal(old_delta, delta)
                state["position"] += len(images)
                for key in ("outer_updates", "inner_updates", "backward_passes", "gradient_images"):
                    state[key] += stats[key]
                state["outer_images"] += len(images)
                state["nonzero_gradients"] += int(stats["gradient_l2"] > 0)
                state["training_seconds"] += time.monotonic() - step_started
                loss_sum += stats["loss"] * stats["gradient_images"]
                loss_images += stats["gradient_images"]
                progress.update(stats["gradient_images"])
                progress.set_postfix(epoch=f"{state['outer_images']/size:.2f}", outer=state["outer_updates"],
                                     inner=stats["inner_updates"], loss=f"{stats['loss']:.3f}", refresh=False)
                if state["gradient_images"] == fixed_budget:
                    save_uap(delta, run_dir / "fixed_perturbation.pt")
                    (run_dir / "fixed_compute.json").write_text(json.dumps({
                        key: state[key] for key in ("gradient_images", "outer_updates", "inner_updates", "backward_passes", "training_seconds")
                    }, indent=2))
                if state["gradient_images"] >= next_evaluation or state["gradient_images"] == budget:
                    train_metrics, _ = evaluate_uap(model, train_monitor, delta, device, beta=attack.beta)
                    val_metrics, val_classes = evaluate_uap(model, validation, delta, device, beta=attack.beta)
                    (run_dir / "validation_metrics.json").write_text(json.dumps(val_metrics, indent=2))
                    pd.DataFrame(val_classes).to_csv(run_dir / "validation_class_metrics.csv", index=False)
                    if size != 50000 and val_metrics["fooling_rate"] > state["best_validation_fr"]:
                        state["best_validation_fr"] = val_metrics["fooling_rate"]
                        save_uap(delta, run_dir / "best_perturbation.pt")
                    row = {"gradient_images": state["gradient_images"], "outer_updates": state["outer_updates"],
                           "epoch": state["outer_images"] / size, "train_loss": loss_sum / max(loss_images, 1),
                           "train_monitor_FR": train_metrics["fooling_rate"], "validation_FR": val_metrics["fooling_rate"],
                           "validation_ASR": val_metrics["attack_success_rate"], "validation_overlap": size == 50000,
                           "best_validation_FR": state["best_validation_fr"] if size != 50000 else None,
                           "training_seconds": state["training_seconds"], **perturbation_norms(delta)}
                    state["history"].append(row)
                    logging.info("%s", json.dumps(row))
                    progress.set_postfix(epoch=f"{row['epoch']:.2f}", outer=row["outer_updates"],
                                         loss=f"{row['train_loss']:.3f}", FR=f"{row['validation_FR']:.3f}",
                                         best=f"{state['best_validation_fr']:.3f}" if size != 50000 else "overlap-monitor")
                    save()
                    next_evaluation += interval
                    loss_sum, loss_images = 0.0, 0
                if args.stop_after_updates is not None and state["outer_updates"] >= args.stop_after_updates:
                    stop_requested = True
    finally:
        save()
        signal.signal(signal.SIGTERM, previous_sigterm)
        signal.signal(signal.SIGINT, previous_sigint)
    metadata["model_state_sha256_after"] = state_dict_sha256(model)
    metadata["model_state_unchanged"] = metadata["model_state_sha256_after"] == before
    assert metadata["model_state_unchanged"]
    assert all(parameter.grad is None for parameter in model.parameters())
    if smoke and state["gradient_images"] == budget:
        assert state["nonzero_gradients"] > 0 and torch.count_nonzero(delta) > 0
        round_trip = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
        torch.testing.assert_close(round_trip["delta"], load_uap(run_dir / "perturbation.pt"), rtol=0, atol=0)
        metadata["smoke_passed"] = True
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Artifacts: {run_dir}")


def evaluate_run(config, run_dir, dataset, device, summary_root):
    run_dir = Path(run_dir)
    metadata = json.loads((run_dir / "metadata.json").read_text())
    if not metadata["complete"] or metadata["smoke"]:
        raise ValueError("Evaluate only completed main runs")
    cfg = dict(config["models"][config["surrogate"]])
    cfg["weights_path"] = str((ROOT / cfg["weights_path"]).resolve())
    model = get_model(ModelConfig(**cfg), device=str(device)).eval().requires_grad_(False)
    if state_dict_sha256(model) != metadata["model_state_sha256"]:
        raise ValueError("Evaluation model differs from the training model")
    metrics, class_rows = {}, []
    summary = []
    for label, filename in (("fixed", "fixed_perturbation.pt"), ("extended", "perturbation.pt"), ("best_validation", "best_perturbation.pt")):
        delta = load_uap(run_dir / filename, map_location=device)
        values, classes = evaluate_uap(model, loader_for(dataset, np.arange(len(dataset)), 500), delta, device)
        values.update(perturbation_norms(delta))
        metrics[label] = values
        class_rows.extend({"checkpoint": label, **row} for row in classes)
        if label != "best_validation":
            compute = json.loads((run_dir / "fixed_compute.json").read_text()) if label == "fixed" else metadata
            summary.append({"method": metadata["method"], "train_size": metadata["train_size"],
                            "compute_budget": label, "gradient_images": compute["gradient_images"],
                            "clean_ACC": values["clean_accuracy"], "UAP_ACC": values["adversarial_accuracy"],
                            "FR": values["fooling_rate"], "ASR": values["attack_success_rate"],
                            "L2": values["l2"], "training_seconds": compute["training_seconds"]})
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(class_rows).to_csv(run_dir / "class_metrics.csv", index=False)
    pd.DataFrame(summary).to_csv(run_dir / "summary.csv", index=False)
    train_cfg = dict(config["dataset"])
    train_cfg.update(train=True, augment=False, download=False)
    train_cfg["root_dir"] = str((ROOT / train_cfg["root_dir"]).resolve())
    full_train = get_dataset(DatasetConfig(**train_cfg))
    final_delta = load_uap(run_dir / "perturbation.pt", map_location=device)
    train_values, _ = evaluate_uap(model, loader_for(full_train, np.load(run_dir / "train_indices.npy"), 500), final_delta, device)
    metrics["train_final"] = train_values
    metrics["test_is_independent_holdout"] = False
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    summary_root = Path(summary_root)
    summary_paths = summary_files(summary_root, run_dir)
    pd.concat([pd.read_csv(path).assign(run_dir=str(path.parent)) for path in summary_paths], ignore_index=True).to_csv(summary_root / "summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "smoke", "freeze", "train", "evaluate"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--device")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke-updates", type=int, default=2)
    parser.add_argument("--stop-after-updates", type=int, help="Gracefully stop at an outer-update boundary; useful to verify resume")
    args = parser.parse_args()
    config = load_config(args.config)
    root = args.output_root or ROOT / config["output_root"]
    root.mkdir(parents=True, exist_ok=True)
    set_seed(int(config["seed"]))
    torch.set_num_threads(4)
    values = dict(config["dataset"])
    values.update(train=args.action != "evaluate", augment=False, download=False)
    values["root_dir"] = str((ROOT / values["root_dir"]).resolve())
    dataset = get_dataset(DatasetConfig(**values))
    if args.action == "evaluate":
        if args.run_dir is None:
            parser.error("--run-dir is required for evaluate")
        evaluate_run(config, args.run_dir, dataset, get_device(args.device or config["device"]), root)
        return
    indices = prepare_indices(dataset.targets, root / "indices", seed=int(config["seed"]),
                              validation_per_class=int(config["ablation"]["validation_per_class"]))
    if args.action == "prepare":
        print((root / "indices/metadata.json").read_text())
    elif args.action == "freeze":
        if args.run_dir is None:
            parser.error("--run-dir must reference a successful smoke test")
        smoke_meta = json.loads((args.run_dir / "metadata.json").read_text())
        if not smoke_meta.get("smoke_passed"):
            raise ValueError("Successful smoke test required before freeze")
        recipe = protocol(config)
        smoke_state = torch.load(args.run_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
        if not smoke_meta.get("complete") or smoke_state["protocol_hash"] != digest(recipe):
            raise ValueError("Smoke test is incomplete or used a different protocol/source")
        (root / "protocol_frozen.json").write_text(json.dumps({
            "protocol_hash": digest(recipe), "protocol": recipe, "smoke_run": str(args.run_dir),
            "smoke_device": smoke_meta["device"], "frozen_at": time.time(),
        }, indent=2))
        print("Protocol frozen without reading test data")
    else:
        run_training(config, args, dataset, indices, root)


if __name__ == "__main__":
    main()
