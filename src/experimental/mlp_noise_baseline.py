"""Linear/MLP classifiers and fixed random noise masks, in raw pixel units."""

import hashlib
import json
import random
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm

from src.adversaries.evaluation import prediction_metrics, perturbation_norms
from src.config.models import CIFAR10_MEAN, CIFAR10_STD
from src.models.api import NormalizedClassifier


SEEDS = (42, 43, 44, 45, 46)
MASK_SEEDS = (1042, 1043, 1044, 1045, 1046)
FRACTIONS = (0.1, 0.25, 0.5, 1.0)
AUGMENTATIONS = ("baseline", "flip", "crop", "gaussian", "all")
METRICS = ("Clean_ACC", "Perturbed_ACC", "FR", "ASR")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_classifier(architecture):
    if architecture == "logistic_regression":
        layers = nn.Sequential(nn.Flatten(), nn.Linear(3072, 10))
    elif architecture == "mlp":
        layers = nn.Sequential(
            nn.Flatten(), nn.Linear(3072, 512), nn.ReLU(),
            nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 10),
        )
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    return NormalizedClassifier(layers, CIFAR10_MEAN, CIFAR10_STD)


def generate_noise_mask(epsilon: float, generator: torch.Generator) -> torch.Tensor:
    noise = torch.randn(1, 3, 32, 32, generator=generator)
    return epsilon * noise / noise.abs().max()


def stratified_indices(targets, seed=2026, validation_fraction=0.1):
    """One fixed class-stratified split; nested prefixes *within each class*."""
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    validation, by_class = [], []
    for label in range(10):
        shuffled = rng.permutation(np.flatnonzero(targets == label))
        n = round(len(shuffled) * validation_fraction)
        if n < 1 or n >= len(shuffled):
            raise ValueError("Every class must have training and validation samples")
        validation.extend(shuffled[:n])
        by_class.append(shuffled[n:])
    result = {"validation": np.sort(validation)}
    for fraction in FRACTIONS:
        result[f"train_{int(fraction * 100)}"] = np.sort(np.concatenate([
            ids[:int(len(ids) * fraction)] for ids in by_class
        ]))
    return result


def experiment_runs(seeds=SEEDS):
    runs = []
    for architecture in ("logistic_regression", "mlp"):
        for seed in seeds:
            runs.append(dict(architecture=architecture, fraction=1.0,
                             augmentation="baseline", seed=seed))
    for fraction in FRACTIONS[:-1]:
        for seed in seeds:
            runs.append(dict(architecture="mlp", fraction=fraction,
                             augmentation="baseline", seed=seed))
    for augmentation in AUGMENTATIONS[1:]:
        for seed in seeds:
            runs.append(dict(architecture="mlp", fraction=1.0,
                             augmentation=augmentation, seed=seed))
    return runs


def run_id(run):
    return (f"{run['architecture']}_{int(run['fraction'] * 100):03d}_"
            f"{run['augmentation']}_seed{run['seed']}")


def augment_pixels(images, kind, generator):
    """Independent per-image draws; crop/flip/noise, then clamp before normalization.

    Tensor crop is equivalent to RandomCrop(32, padding=4, padding_mode='constant').
    Separate RNG from sample ordering preserves paired minibatch orders across recipes.
    """
    if kind not in AUGMENTATIONS:
        raise ValueError(kind)
    count = len(images)
    device = images.device
    if kind in ("crop", "all"):
        offsets = torch.randint(0, 9, (count, 2), generator=generator).to(device)
        padded = F.pad(images, (4, 4, 4, 4))
        rows = offsets[:, 0, None, None] + torch.arange(32, device=device)[None, :, None]
        cols = offsets[:, 1, None, None] + torch.arange(32, device=device)[None, None, :]
        images = padded.permute(0, 2, 3, 1)[
            torch.arange(count, device=device)[:, None, None], rows, cols
        ].permute(0, 3, 1, 2).contiguous()
    if kind in ("flip", "all"):
        flip = (torch.rand(count, generator=generator) < 0.5).to(device)
        images = torch.where(flip[:, None, None, None], images.flip(-1), images)
    if kind in ("gaussian", "all"):
        # A new draw for every image and every visit; NOT a fixed evaluation mask.
        noise = torch.randn(images.shape, generator=generator).to(device)
        images = (images + 0.02 * noise).clamp(0, 1)
    return images


def pixel_tensors(dataset, device):
    # CIFAR10 .data is uint8 NHWC. Cache in device memory to avoid PIL/loader overhead.
    images = torch.from_numpy(dataset.data).permute(0, 3, 1, 2)
    return (images.to(device=device, dtype=torch.float32).div_(255).contiguous(),
            torch.as_tensor(dataset.targets, dtype=torch.long, device=device))


@torch.inference_mode()
def predict(model, images, batch_size=512, noise_mask=None):
    model.eval()
    predictions = []
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size]
        if noise_mask is not None:
            batch = (batch + noise_mask.to(batch.device)).clamp(0, 1)
        predictions.append(model(batch).argmax(1).cpu())
    return torch.cat(predictions)


def train_run(run, images, labels, indices, root, protocol_hash, epochs=30, batch_size=128):
    """Skip verified complete runs; an interrupted run restarts from its initial seed."""
    name = run_id(run)
    folder = Path(root) / "runs" / name
    checkpoint = Path(root) / "checkpoints" / f"{name}.pt"
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    done = folder / "complete.json"
    if done.exists():
        metadata = json.loads(done.read_text())
        if metadata["protocol_hash"] != protocol_hash or metadata["run"] != run:
            raise ValueError(f"Changed configuration for {name}; use another output root")
        if (sha256(checkpoint) != metadata["checkpoint_sha256"] or
                sha256(folder / "history.csv") != metadata["history_sha256"]):
            raise ValueError(f"Corrupt completed run: {name}")
        return metadata
    set_seed(run["seed"])
    model = make_classifier(run["architecture"]).to(images.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    order_rng = torch.Generator().manual_seed(run["seed"] + 10000)
    augmentation_rng = torch.Generator().manual_seed(run["seed"] + 20000)
    train_ids = torch.as_tensor(indices[f"train_{int(run['fraction'] * 100)}"],
                                device=images.device)
    val_ids = torch.as_tensor(indices["validation"], device=images.device)
    val_images, val_labels = images[val_ids], labels[val_ids].cpu()
    best_accuracy, history = -1.0, []
    started = time.perf_counter()
    for epoch in tqdm(range(1, epochs + 1), desc=name, unit="epoch"):
        epoch_started = time.perf_counter()
        model.train()
        order = train_ids[torch.randperm(len(train_ids), generator=order_rng).to(images.device)]
        loss_sum = torch.zeros((), device=images.device)
        correct = torch.zeros((), device=images.device)
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            batch = augment_pixels(images[ids], run["augmentation"], augmentation_rng)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = F.cross_entropy(logits, labels[ids])
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(ids)
            correct += logits.detach().argmax(1).eq(labels[ids]).sum()
        validation_accuracy = float(predict(model, val_images).eq(val_labels).double().mean())
        if validation_accuracy > best_accuracy:  # Earliest epoch wins exact ties.
            best_accuracy, best_epoch = validation_accuracy, epoch
            temporary = checkpoint.with_suffix(".tmp")
            state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            torch.save(dict(state_dict=state, run=run,
                            protocol_hash=protocol_hash, best_epoch=epoch,
                            validation_accuracy=best_accuracy), temporary)
            temporary.replace(checkpoint)
        history.append(dict(run_id=name, **run, epoch=epoch, train_examples=len(train_ids),
                            train_loss=float(loss_sum) / len(train_ids),
                            train_accuracy=float(correct) / len(train_ids),
                            validation_accuracy=validation_accuracy,
                            epoch_seconds=time.perf_counter() - epoch_started))
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
    metadata = dict(run=run, protocol_hash=protocol_hash, best_epoch=best_epoch,
                    best_validation_accuracy=best_accuracy, epochs=epochs,
                    seconds=time.perf_counter() - started,
                    checkpoint_sha256=sha256(checkpoint),
                    history_sha256=sha256(folder / "history.csv"))
    write_json(done, metadata)
    return metadata


def prediction_tables(clean, perturbed, labels, info, mask_seeds=MASK_SEEDS):
    rows, class_rows = [], []
    for seed, after in zip(mask_seeds, perturbed, strict=True):
        metrics, classes = prediction_metrics(clean, after, labels)
        rows.append(dict(**info, mask_seed=seed, examples=metrics["examples"],
                         Clean_ACC=metrics["clean_accuracy"],
                         Perturbed_ACC=metrics["adversarial_accuracy"],
                         FR=metrics["fooling_rate"], ASR=metrics["attack_success_rate"],
                         eligible=metrics["eligible_examples"],
                         successful=metrics["successful_examples"]))
        class_rows.extend(dict(**info, mask_seed=seed, **row) for row in classes)
    return rows, class_rows


def summarize_crossed(table):
    """Primary uncertainty: model-seed SD after averaging masks (not pooled 25 SD).

    Also report SD of mask means and RMS within-model mask SD. These descriptive
    quantities are not independent variance components or confidence intervals.
    """
    summaries = []
    keys = ["architecture", "fraction", "augmentation"]
    for values, group in table.groupby(keys, sort=False):
        row = dict(zip(keys, values, strict=True))
        row.update(n_models=group.run_id.nunique(), n_masks=group.mask_seed.nunique(),
                   n_combinations=len(group), std_ddof=1)
        for metric in METRICS:
            model_means = group.groupby("run_id")[metric].mean()
            mask_means = group.groupby("mask_seed")[metric].mean()
            within = group.groupby("run_id")[metric].std(ddof=1)
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_model_seed_std"] = model_means.std(ddof=1)
            row[f"{metric}_mask_mean_std"] = mask_means.std(ddof=1)
            row[f"{metric}_within_model_mask_std_rms"] = np.sqrt((within ** 2).mean())
            row[f"{metric}_crossed_cell_std"] = group[metric].std(ddof=1)
            row[f"{metric}_std"] = (model_means.std(ddof=1) if len(model_means) > 1
                                      else mask_means.std(ddof=1))
        summaries.append(row)
    return pd.DataFrame(summaries)
