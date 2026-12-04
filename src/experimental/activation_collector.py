"""Streaming latent-shift collection and sample-level representation analysis."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.adversaries.gradient import (
    alignment_ratio_from_sums,
    directional_alignment_from_sum,
)


LAYER_NAMES = (
    "input",
    "conv1",
    "layer1",
    "layer2",
    "layer3",
    "layer4",
    "avgpool",
    "fc",
)


class ResNet18ActivationCollector:
    """Capture raw input and selected ResNet-18 module outputs with hooks.

    The project model is a ``NormalizedClassifier`` wrapping a torchvision
    ResNet-18. ``input`` is captured before wrapper normalization; all other
    activations are outputs of the named backbone modules.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        backbone = getattr(model, "classifier", model)
        required = LAYER_NAMES[1:]
        missing = [name for name in required if not hasattr(backbone, name)]
        if missing:
            raise ValueError(
                "Expected a ResNet-18 backbone with modules "
                f"{required}; missing {missing}"
            )
        self.backbone = backbone
        self._activations: dict[str, torch.Tensor] = {}
        self._handles: list[Any] = []
        self._active = False

    def __enter__(self) -> "ResNet18ActivationCollector":
        if self._active:
            raise RuntimeError("Activation collector is already active")
        self._activations.clear()
        self._handles = []

        for name in LAYER_NAMES[1:]:
            module = getattr(self.backbone, name)

            def save_output(_module, _inputs, output, layer_name=name):
                if not torch.is_tensor(output):
                    raise TypeError(
                        f"Expected tensor output from ResNet layer {layer_name!r}"
                    )
                value = output.detach().to(device="cpu", dtype=torch.float32)
                if not torch.isfinite(value).all():
                    raise FloatingPointError(
                        f"Non-finite activation detected in layer {layer_name!r}"
                    )
                self._activations[layer_name] = value

            self._handles.append(module.register_forward_hook(save_output))
        self._active = True
        return self

    def __call__(self, raw_images: torch.Tensor) -> dict[str, torch.Tensor]:
        if not self._active:
            raise RuntimeError("Use the collector inside a `with` block")
        if raw_images.ndim != 4:
            raise ValueError("raw_images must have shape [N,C,H,W]")

        self._activations.clear()
        with torch.no_grad():
            self.model(raw_images)

        absent = set(LAYER_NAMES[1:]) - self._activations.keys()
        if absent:
            raise RuntimeError(f"Forward hooks did not capture layers: {sorted(absent)}")

        raw = raw_images.detach().to(device="cpu", dtype=torch.float32)
        if not torch.isfinite(raw).all():
            raise FloatingPointError("Non-finite raw input detected")
        return {"input": raw, **self._activations}

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._activations.clear()
        self._active = False

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self.close()
        return False


class _ShiftAccumulator:
    """Accumulate global and class-wise alignment without keeping all shifts."""

    def __init__(
        self,
        feature_dim: int,
        class_count: int,
        *,
        absolute_zero_epsilon: float,
        relative_zero_epsilon: float,
    ):
        self.feature_dim = feature_dim
        self.n_classes = class_count
        self.absolute_zero_epsilon = absolute_zero_epsilon
        self.relative_zero_epsilon = relative_zero_epsilon
        self.sum_shift = np.zeros(feature_dim, dtype=np.float64)
        self.sum_unit_shift = np.zeros(feature_dim, dtype=np.float64)
        self.sum_norms = 0.0
        self.total_count = 0
        self.zero_count = 0
        self.class_sum_shift = np.zeros((class_count, feature_dim), dtype=np.float64)
        self.class_sum_unit_shift = np.zeros(
            (class_count, feature_dim), dtype=np.float64
        )
        self.class_sum_norms = np.zeros(class_count, dtype=np.float64)
        self.class_counts = np.zeros(class_count, dtype=np.int64)
        self.class_nonzero_count = np.zeros(class_count, dtype=np.int64)

    def update(
        self,
        shift: torch.Tensor,
        clean_activation: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        batch = shift.shape[0]
        flat_shift = shift.reshape(batch, -1).to(dtype=torch.float32, device="cpu")
        flat_clean = clean_activation.reshape(batch, -1).to(
            dtype=torch.float32, device="cpu"
        )
        flat_shift64 = flat_shift.to(dtype=torch.float64)
        norms = torch.linalg.vector_norm(flat_shift, dim=1)
        clean_norms = torch.linalg.vector_norm(flat_clean, dim=1)
        threshold = self.absolute_zero_epsilon + (
            self.relative_zero_epsilon * clean_norms
        )
        valid = norms > threshold
        labels_cpu = labels.detach().to(device="cpu", dtype=torch.long)

        self.sum_shift += flat_shift64.sum(dim=0).numpy()
        self.sum_norms += float(norms.to(torch.float64).sum().item())
        self.total_count += batch
        self.zero_count += int((~valid).sum().item())
        if valid.any():
            normalized = flat_shift[valid] / norms[valid, None]
            self.sum_unit_shift += normalized.to(torch.float64).sum(dim=0).numpy()

        for class_id in labels_cpu.unique().tolist():
            class_mask = labels_cpu == class_id
            self.class_counts[class_id] += int(class_mask.sum().item())
            self.class_sum_shift[class_id] += flat_shift64[class_mask].sum(dim=0).numpy()
            class_norms = norms[class_mask]
            class_valid = valid[class_mask]
            self.class_sum_norms[class_id] += float(
                class_norms.to(torch.float64).sum().item()
            )
            self.class_nonzero_count[class_id] += int(class_valid.sum().item())
            if class_valid.any():
                class_vectors = flat_shift[class_mask][class_valid]
                unit = class_vectors / class_norms[class_valid, None]
                self.class_sum_unit_shift[class_id] += unit.to(torch.float64).sum(
                    dim=0
                ).numpy()

        norm_array = norms.numpy().astype(np.float32, copy=False)
        relative = norm_array / (
            clean_norms.numpy().astype(np.float32, copy=False) + 1e-12
        )
        return norm_array, relative, (~valid).numpy()

    def global_metrics(self) -> dict[str, float | int]:
        return {
            "examples": int(self.total_count),
            "zero_or_near_zero_count": int(self.zero_count),
            "zero_or_near_zero_fraction": (
                self.zero_count / self.total_count if self.total_count else float("nan")
            ),
            "alignment_ratio": alignment_ratio_from_sums(
                torch.from_numpy(self.sum_shift), self.sum_norms
            ),
            "direction_only_alignment": directional_alignment_from_sum(
                torch.from_numpy(self.sum_unit_shift), self.total_count - self.zero_count
            ),
            "mean_shift_l2": (
                self.sum_norms / self.total_count if self.total_count else float("nan")
            ),
        }

    def class_metrics(self, class_id: int) -> dict[str, float | int]:
        count = int(self.class_counts[class_id])
        nonzero = int(self.class_nonzero_count[class_id])
        return {
            "examples": count,
            "zero_or_near_zero_count": count - nonzero,
            "zero_or_near_zero_fraction": (
                (count - nonzero) / count if count else float("nan")
            ),
            "alignment_ratio": alignment_ratio_from_sums(
                torch.from_numpy(self.class_sum_shift[class_id]),
                self.class_sum_norms[class_id],
            ),
            "direction_only_alignment": directional_alignment_from_sum(
                torch.from_numpy(self.class_sum_unit_shift[class_id]), nonzero
            ),
            "mean_shift_l2": (
                self.class_sum_norms[class_id] / count if count else float("nan")
            ),
        }

    def class_cosine_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        class_means = np.zeros_like(self.class_sum_shift)
        class_unit_means = np.zeros_like(self.class_sum_unit_shift)
        for class_id in range(self.n_classes):
            count = self.class_counts[class_id]
            nonzero = self.class_nonzero_count[class_id]
            if count:
                class_means[class_id] = self.class_sum_shift[class_id] / count
            if nonzero:
                class_unit_means[class_id] = (
                    self.class_sum_unit_shift[class_id] / nonzero
                )
        return _cosine_matrix(class_means), _cosine_matrix(class_unit_means)


def _cosine_matrix(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=1)
    denominator = norms[:, None] * norms[None, :]
    result = np.full((len(vectors), len(vectors)), np.nan, dtype=np.float64)
    valid = denominator > eps
    result[valid] = (vectors @ vectors.T)[valid] / denominator[valid]
    return np.clip(result, -1.0, 1.0)


def state_dict_sha256(model: nn.Module) -> str:
    """Fingerprint model weights and buffers to verify inference is read-only."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().to(device="cpu").contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(value.tobytes())
    return digest.hexdigest()


def iter_activation_batches(
    model: nn.Module,
    loader,
    perturbation: torch.Tensor,
    *,
    expected_labels: np.ndarray | torch.Tensor,
):
    """Yield ordered batches of labels and clean/perturbed CPU activations.

    Images must be raw [N,C,H,W] tensors in [0,1]; the single [1,C,H,W]
    perturbation is added before clamping to [0,1]. Each result contains
    ``(offset, labels_cpu_long, clean_activations, perturbed_activations)``.
    Only batch-sized activations are retained. Exhaust the iterator to verify
    the final example count and unchanged model state; close it if stopping
    early to remove hooks. The model is left in eval mode.
    """
    expected = torch.as_tensor(expected_labels, device="cpu")
    if expected.ndim != 1:
        raise ValueError("expected_labels must have shape [N]")
    device = next(model.parameters()).device
    delta = torch.as_tensor(perturbation, dtype=torch.float32, device=device).detach()
    if delta.ndim != 4 or delta.shape[0] != 1:
        raise ValueError("Expected perturbation shape [1,C,H,W]")
    if not torch.isfinite(delta).all():
        raise FloatingPointError("Perturbation contains NaN or Inf")

    model_hash_before = state_dict_sha256(model)
    model.eval()
    offset = 0
    with ResNet18ActivationCollector(model) as collector:
        for images, labels in loader:
            if images.ndim != 4 or images.shape[1:] != delta.shape[1:]:
                raise ValueError("Images must have shape [N,C,H,W] matching perturbation")
            if labels.ndim != 1 or labels.shape[0] != images.shape[0]:
                raise ValueError("labels must have shape [N] matching images")
            end = offset + images.shape[0]
            if end > len(expected):
                raise ValueError("Loader yielded more examples than expected_labels")
            labels_cpu = labels.detach().to(device="cpu", dtype=torch.long)
            if not torch.equal(labels_cpu, expected[offset:end]):
                raise ValueError(f"Label mismatch for dataset indices {offset}:{end}")

            images = images.detach().to(device=device, dtype=torch.float32)
            if not torch.isfinite(images).all():
                raise FloatingPointError("Raw images contain NaN or Inf")
            if ((images < 0.0) | (images > 1.0)).any():
                raise ValueError("Raw images must be in [0,1]")
            clean_activations = collector(images)
            perturbed_activations = collector((images + delta).clamp(0.0, 1.0))
            yield offset, labels_cpu, clean_activations, perturbed_activations
            offset = end

    if offset != len(expected):
        raise ValueError(f"Expected {len(expected)} examples, received {offset}")
    if state_dict_sha256(model) != model_hash_before:
        raise RuntimeError("Model state changed during activation collection")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect_latent_shifts(
    model: nn.Module,
    loader,
    perturbations: OrderedDict[str, torch.Tensor],
    *,
    expected_labels: np.ndarray,
    sample_ids: np.ndarray,
    class_names: list[str],
    output_dir: str | Path,
    absolute_zero_epsilon: float = 1e-12,
    relative_zero_epsilon: float = 1e-8,
) -> dict[str, Path]:
    """Collect full-test streaming shift metrics and sampled spatial activations.

    The loader must be deterministic and non-shuffled, with indices matching
    ``expected_labels``. Only activations for ``sample_ids`` are retained; all
    alignment, class, norm, clipping, and zero-vector statistics use every item.
    """
    if not perturbations:
        raise ValueError("At least one perturbation condition is required")
    sample_ids = np.asarray(sample_ids, dtype=np.int64)
    if len(np.unique(sample_ids)) != len(sample_ids):
        raise ValueError("sample_ids must be unique")
    if sample_ids.min(initial=0) < 0 or sample_ids.max(initial=-1) >= len(expected_labels):
        raise ValueError("sample_ids are outside the dataset index range")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    model_hash_before = state_dict_sha256(model)

    device = next(model.parameters()).device
    normalized_perturbations: OrderedDict[str, torch.Tensor] = OrderedDict()
    for name, delta in perturbations.items():
        value = torch.as_tensor(delta, dtype=torch.float32, device=device)
        if value.ndim != 4 or value.shape[0] != 1:
            raise ValueError(f"{name}: expected perturbation shape [1,C,H,W]")
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"{name}: perturbation contains NaN or Inf")
        normalized_perturbations[name] = value

    n_examples = len(expected_labels)
    sample_ids = np.asarray(sample_ids, dtype=np.int64)
    sample_labels = np.asarray(expected_labels, dtype=np.int64)[sample_ids]
    sample_position = {int(index): pos for pos, index in enumerate(sample_ids)}
    condition_names = list(normalized_perturbations)
    condition_index = {name: pos for pos, name in enumerate(condition_names)}
    layer_index = {name: pos for pos, name in enumerate(LAYER_NAMES)}
    n_classes = len(class_names)

    accumulators: dict[tuple[str, str], _ShiftAccumulator] = {}
    per_image_norms: np.ndarray | None = None
    per_image_relative: np.ndarray | None = None
    per_image_zero: np.ndarray | None = None
    clipping_fraction = np.zeros((len(condition_names), n_examples), dtype=np.float32)
    sample_activations: dict[str, np.ndarray] = {}
    activation_shapes: dict[str, list[int]] = {}
    offset = 0
    clipping_sums = np.zeros(len(condition_names), dtype=np.float64)
    parameter_norms = {}

    for name, delta in normalized_perturbations.items():
        parameter_norms[name] = {
            "linf": float(delta.abs().max().item()),
            "l2": float(torch.linalg.vector_norm(delta).item()),
        }

    with ResNet18ActivationCollector(model) as collector:
        for images, labels in loader:
            batch_size = int(labels.shape[0])
            end = offset + batch_size
            if end > n_examples:
                raise ValueError("Loader yielded more examples than expected_labels")
            if not torch.equal(
                labels.detach().cpu().to(torch.long),
                torch.as_tensor(expected_labels[offset:end], dtype=torch.long),
            ):
                raise ValueError(f"Label mismatch for dataset indices {offset}:{end}")

            images = images.to(device=device, dtype=torch.float32)
            clean_activations = collector(images)
            if per_image_norms is None:
                per_image_norms = np.full(
                    (len(condition_names), len(LAYER_NAMES), n_examples),
                    np.nan,
                    dtype=np.float32,
                )
                per_image_relative = np.full_like(per_image_norms, np.nan)
                per_image_zero = np.ones(per_image_norms.shape,  dtype=bool)
                for layer in LAYER_NAMES:
                    activation_shapes[layer] = list(clean_activations[layer].shape[1:])
                    feature_dim = int(np.prod(activation_shapes[layer]))
                    for condition in condition_names:
                        accumulators[(condition, layer)] = _ShiftAccumulator(
                            feature_dim,
                            n_classes,
                            absolute_zero_epsilon=absolute_zero_epsilon,
                            relative_zero_epsilon=relative_zero_epsilon,
                        )

            batch_indices = range(offset, end)
            selected_pairs = [
                (batch_pos, sample_position[index])
                for batch_pos, index in enumerate(batch_indices)
                if index in sample_position
            ]
            if selected_pairs:
                batch_positions = [pair[0] for pair in selected_pairs]
                sample_positions = [pair[1] for pair in selected_pairs]
                for layer, activation in clean_activations.items():
                    key = f"clean__{layer}"
                    if key not in sample_activations:
                        sample_activations[key] = np.empty(
                            (len(sample_ids), *activation.shape[1:]), dtype=np.float16
                        )
                    sample_activations[key][sample_positions] = (
                        activation[batch_positions].numpy().astype(np.float16)
                    )

            for condition, delta in normalized_perturbations.items():
                unbounded = images + delta
                perturbed_input = unbounded.clamp(0.0, 1.0)
                clipped = ((unbounded < 0.0) | (unbounded > 1.0)).flatten(1).float().mean(1)
                clipping_fraction[condition_index[condition], offset:end] = (
                    clipped.detach().cpu().numpy()
                )
                clipping_sums[condition_index[condition]] += float(clipped.sum().item())
                perturbed_activations = collector(perturbed_input)

                if selected_pairs:
                    for layer, activation in perturbed_activations.items():
                        key = f"{condition}__{layer}"
                        if key not in sample_activations:
                            sample_activations[key] = np.empty(
                                (len(sample_ids), *activation.shape[1:]),
                                dtype=np.float16,
                            )
                        sample_activations[key][sample_positions] = (
                            activation[batch_positions].numpy().astype(np.float16)
                        )

                for layer in LAYER_NAMES:
                    clean_layer = clean_activations[layer]
                    shift = perturbed_activations[layer] - clean_layer
                    norms, relative, zeros = accumulators[(condition, layer)].update(
                        shift,
                        clean_layer,
                        labels,
                    )
                    ci = condition_index[condition]
                    li = layer_index[layer]
                    per_image_norms[ci, li, offset:end] = norms
                    per_image_relative[ci, li, offset:end] = relative
                    per_image_zero[ci, li, offset:end] = zeros

            offset = end

    if offset != n_examples:
        raise ValueError(f"Expected {n_examples} examples, received {offset}")
    if per_image_norms is None or per_image_relative is None or per_image_zero is None:
        raise ValueError("The test loader was empty")

    model_hash_after = state_dict_sha256(model)
    if model_hash_before != model_hash_after:
        raise RuntimeError("Model state changed during activation collection")
    if not np.isfinite(per_image_norms).all() or not np.isfinite(per_image_relative).all():
        raise FloatingPointError("Non-finite per-image shift metric detected")
    if any(not np.isfinite(value).all() for value in sample_activations.values()):
        raise FloatingPointError("Non-finite sampled activation detected")

    summary_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    cosine_arrays: dict[str, np.ndarray] = {}
    for condition in condition_names:
        for layer in LAYER_NAMES:
            accumulator = accumulators[(condition, layer)]
            row = {
                "condition": condition,
                "layer": layer,
                **accumulator.global_metrics(),
                "mean_relative_shift": float(
                    per_image_relative[condition_index[condition], layer_index[layer]].mean()
                ),
                "median_relative_shift": float(
                    np.median(
                        per_image_relative[condition_index[condition], layer_index[layer]]
                    )
                ),
                "absolute_zero_epsilon": absolute_zero_epsilon,
                "relative_zero_epsilon": relative_zero_epsilon,
            }
            summary_rows.append(row)
            raw_cosine, normalized_cosine = accumulator.class_cosine_matrices()
            cosine_arrays[f"raw__{condition}__{layer}"] = raw_cosine.astype(np.float32)
            cosine_arrays[f"unit__{condition}__{layer}"] = normalized_cosine.astype(
                np.float32
            )
            for class_id, class_name in enumerate(class_names):
                class_rows.append(
                    {
                        "condition": condition,
                        "layer": layer,
                        "class_id": class_id,
                        "class_name": class_name,
                        **accumulator.class_metrics(class_id),
                    }
                )

    paths = {
        "summary": output_dir / "shift_summary.csv",
        "class_summary": output_dir / "class_shift_summary.csv",
        "per_image": output_dir / "per_image_shift_stats.npz",
        "sample_activations": output_dir / "sample_activations.npz",
        "class_cosines": output_dir / "inter_class_cosines.npz",
        "metadata": output_dir / "metadata.json",
        "noise_masks": output_dir / "noise_masks.pt",
    }
    _write_csv(paths["summary"], summary_rows)
    _write_csv(paths["class_summary"], class_rows)
    np.savez_compressed(
        paths["per_image"],
        image_indices=np.arange(n_examples, dtype=np.int64),
        labels=np.asarray(expected_labels, dtype=np.int64),
        conditions=np.asarray(condition_names),
        layers=np.asarray(LAYER_NAMES),
        shift_l2=per_image_norms,
        relative_shift_l2=per_image_relative,
        zero_or_near_zero=per_image_zero,
        input_clipping_fraction=clipping_fraction,
    )
    sample_archive = {
        "sample_ids": sample_ids,
        "labels": sample_labels,
        **sample_activations,
    }
    np.savez_compressed(paths["sample_activations"], **sample_archive)
    np.savez_compressed(paths["class_cosines"], **cosine_arrays)
    torch.save(
        {name: value.detach().cpu() for name, value in normalized_perturbations.items()},
        paths["noise_masks"],
    )

    metadata = {
        "dataset": "CIFAR-10 test",
        "n_examples": n_examples,
        "n_classes": n_classes,
        "layer_names": list(LAYER_NAMES),
        "hooked_backbone_modules": list(LAYER_NAMES[1:]),
        "conditions": condition_names,
        "activation_states": ["clean", *condition_names],
        "sample_ids": sample_ids.tolist(),
        "sample_labels": sample_labels.tolist(),
        "sample_activation_dtype": "float16",
        "streaming_metric_dtype": "float64 accumulators; per-image metrics float32",
        "activation_shapes_per_batch": activation_shapes,
        "zero_vector_rule": (
            "near-zero when shift_l2 <= absolute_zero_epsilon + "
            "relative_zero_epsilon * clean_activation_l2; excluded from direction-only "
            "means and counted in zero_or_near_zero_fraction"
        ),
        "absolute_zero_epsilon": absolute_zero_epsilon,
        "relative_zero_epsilon": relative_zero_epsilon,
        "perturbation_norms": parameter_norms,
        "mean_input_clipped_fraction": {
            name: float(clipping_sums[i] / n_examples)
            for i, name in enumerate(condition_names)
        },
        "model_state_sha256_before": model_hash_before,
        "model_state_sha256_after": model_hash_after,
        "model_state_unchanged": model_hash_before == model_hash_after,
    }
    paths["metadata"].write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return paths



def _pairwise_euclidean_and_cosine(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(features, dtype=np.float32).reshape(len(features), -1)
    gram = x @ x.T
    squared_norms = np.einsum("ij,ij->i", x, x)
    squared_distances = np.maximum(
        squared_norms[:, None] + squared_norms[None, :] - 2.0 * gram, 0.0
    )
    euclidean = np.sqrt(squared_distances).astype(np.float32, copy=False)
    denominators = np.sqrt(squared_norms[:, None] * squared_norms[None, :])
    cosine = np.full_like(gram, np.nan, dtype=np.float32)
    valid = denominators > 1e-12
    cosine[valid] = gram[valid] / denominators[valid]
    cosine = np.clip(cosine, -1.0, 1.0)
    return euclidean, cosine


def analyze_sample_distances(
    activation_archive: str | Path,
    output_dir: str | Path,
    *,
    class_count: int,
) -> dict[str, Path]:
    """Compare pairwise, class-centroid, and own-centroid distances on one sample."""
    activation_archive = Path(activation_archive)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pair_rows: list[dict[str, Any]] = []
    pair_class_rows: list[dict[str, Any]] = []
    centroid_rows: list[dict[str, Any]] = []
    own_centroid_rows: list[dict[str, Any]] = []
    distance_arrays: dict[str, np.ndarray] = {}

    with np.load(activation_archive, allow_pickle=False) as archive:
        sample_ids = archive["sample_ids"].astype(np.int64)
        labels = archive["labels"].astype(np.int64)
        stored_states = [str(value) for value in archive.files if value.endswith("__input")]
        conditions = ["clean"] + [
            name.removesuffix("__input")
            for name in stored_states
            if not name.startswith("clean__")
        ]
        layers = list(LAYER_NAMES)
        if len(np.unique(sample_ids)) != len(sample_ids):
            raise ValueError("sample_ids in activation archive are not unique")

        pair_i, pair_j = np.triu_indices(len(sample_ids), k=1)
        same_class = labels[pair_i] == labels[pair_j]
        pair_groups = {"within_class": same_class, "between_class": ~same_class}

        for layer in layers:
            clean_features = archive[f"clean__{layer}"].astype(np.float32).reshape(
                len(sample_ids), -1
            )
            clean_l2, clean_cos = _pairwise_euclidean_and_cosine(clean_features)
            clean_centroids = np.stack(
                [clean_features[labels == class_id].mean(axis=0) for class_id in range(class_count)]
            )
            clean_centroid_l2, clean_centroid_cos = _pairwise_euclidean_and_cosine(
                clean_centroids
            )
            clean_own_dist = np.zeros(len(sample_ids), dtype=np.float32)
            clean_own_cos = np.zeros(len(sample_ids), dtype=np.float32)
            for class_id in range(class_count):
                mask = labels == class_id
                center = clean_centroids[class_id]
                own = clean_features[mask]
                clean_own_dist[mask] = np.linalg.norm(own - center, axis=1)
                denom = np.linalg.norm(own, axis=1) * np.linalg.norm(center)
                clean_own_cos[mask] = np.divide(
                    own @ center,
                    denom,
                    out=np.full(mask.sum(), np.nan, dtype=np.float32),
                    where=denom > 1e-12,
                )

            for condition in conditions:
                if condition == "clean":
                    continue
                features = archive[f"{condition}__{layer}"].astype(np.float32).reshape(
                    len(sample_ids), -1
                )
                pert_l2, pert_cos = _pairwise_euclidean_and_cosine(features)
                delta_l2 = pert_l2[pair_i, pair_j] - clean_l2[pair_i, pair_j]
                clean_cos_distance = 1.0 - clean_cos[pair_i, pair_j]
                pert_cos_distance = 1.0 - pert_cos[pair_i, pair_j]
                delta_cos_distance = pert_cos_distance - clean_cos_distance

                distance_arrays[f"pair_l2__{condition}__{layer}"] = pert_l2.astype(
                    np.float32
                )
                distance_arrays[f"pair_cosine__{condition}__{layer}"] = pert_cos.astype(
                    np.float32
                )
                for group_name, mask in {"all_pairs": np.ones_like(same_class), **pair_groups}.items():
                    selected = delta_l2[mask]
                    selected_cos = delta_cos_distance[mask]
                    pair_rows.append(
                        {
                            "condition": condition,
                            "layer": layer,
                            "pair_group": group_name,
                            "pairs": int(mask.sum()),
                            "mean_clean_l2": float(clean_l2[pair_i[mask], pair_j[mask]].mean()),
                            "mean_perturbed_l2": float(pert_l2[pair_i[mask], pair_j[mask]].mean()),
                            "mean_delta_l2": float(selected.mean()),
                            "median_delta_l2": float(np.median(selected)),
                            "fraction_l2_closer": float((selected < 0).mean()),
                            "mean_delta_cosine_distance": float(selected_cos.mean()),
                            "fraction_cosine_closer": float((selected_cos < 0).mean()),
                        }
                    )

                for class_id in range(class_count):
                    class_pair_mask = same_class & (labels[pair_i] == class_id)
                    if not class_pair_mask.any():
                        continue
                    values = delta_l2[class_pair_mask]
                    pair_class_rows.append(
                        {
                            "condition": condition,
                            "layer": layer,
                            "class_id": class_id,
                            "pairs": len(values),
                            "mean_delta_l2": float(values.mean()),
                            "median_delta_l2": float(np.median(values)),
                            "fraction_l2_closer": float((values < 0).mean()),
                        }
                    )

                centroids = np.stack(
                    [features[labels == class_id].mean(axis=0) for class_id in range(class_count)]
                )
                centroid_l2, centroid_cos = _pairwise_euclidean_and_cosine(centroids)
                centroid_pairs_i, centroid_pairs_j = np.triu_indices(class_count, k=1)
                centroid_delta_l2 = (
                    centroid_l2[centroid_pairs_i, centroid_pairs_j]
                    - clean_centroid_l2[centroid_pairs_i, centroid_pairs_j]
                )
                centroid_delta_cos = (
                    (1.0 - centroid_cos[centroid_pairs_i, centroid_pairs_j])
                    - (1.0 - clean_centroid_cos[centroid_pairs_i, centroid_pairs_j])
                )
                distance_arrays[f"centroid_l2__{condition}__{layer}"] = centroid_l2
                distance_arrays[f"centroid_cosine__{condition}__{layer}"] = centroid_cos
                centroid_rows.append(
                    {
                        "condition": condition,
                        "layer": layer,
                        "class_pairs": len(centroid_delta_l2),
                        "mean_clean_centroid_l2": float(
                            clean_centroid_l2[centroid_pairs_i, centroid_pairs_j].mean()
                        ),
                        "mean_perturbed_centroid_l2": float(
                            centroid_l2[centroid_pairs_i, centroid_pairs_j].mean()
                        ),
                        "mean_delta_l2": float(centroid_delta_l2.mean()),
                        "fraction_centroids_closer": float((centroid_delta_l2 < 0).mean()),
                        "mean_delta_cosine_distance": float(centroid_delta_cos.mean()),
                        "fraction_cosine_closer": float((centroid_delta_cos < 0).mean()),
                    }
                )

                for class_id in range(class_count):
                    mask = labels == class_id
                    center = centroids[class_id]
                    x = features[mask]
                    current_dist = np.linalg.norm(x - center, axis=1)
                    current_denom = np.linalg.norm(x, axis=1) * np.linalg.norm(center)
                    current_cos = np.divide(
                        x @ center,
                        current_denom,
                        out=np.full(mask.sum(), np.nan, dtype=np.float32),
                        where=current_denom > 1e-12,
                    )
                    dist_delta = current_dist - clean_own_dist[mask]
                    cos_distance_delta = (1.0 - current_cos) - (1.0 - clean_own_cos[mask])
                    own_centroid_rows.append(
                        {
                            "condition": condition,
                            "layer": layer,
                            "class_id": class_id,
                            "examples": int(mask.sum()),
                            "mean_delta_l2_to_own_centroid": float(np.nanmean(dist_delta)),
                            "median_delta_l2_to_own_centroid": float(np.nanmedian(dist_delta)),
                            "fraction_closer_to_own_centroid": float(np.nanmean(dist_delta < 0)),
                            "mean_delta_cosine_distance_to_own_centroid": float(
                                np.nanmean(cos_distance_delta)
                            ),
                        }
                    )

    paths = {
        "pair_summary": output_dir / "pair_distance_summary.csv",
        "pair_class_summary": output_dir / "within_class_pair_summary.csv",
        "centroid_summary": output_dir / "centroid_distance_summary.csv",
        "own_centroid_summary": output_dir / "own_centroid_distance_summary.csv",
        "matrices": output_dir / "distance_matrices.npz",
    }
    _write_csv(paths["pair_summary"], pair_rows)
    _write_csv(paths["pair_class_summary"], pair_class_rows)
    _write_csv(paths["centroid_summary"], centroid_rows)
    _write_csv(paths["own_centroid_summary"], own_centroid_rows)
    np.savez_compressed(paths["matrices"], **distance_arrays)
    return paths


def fit_common_pca(
    activation_archive: str | Path,
    output_path: str | Path,
) -> Path:
    """Project each layer's conditions in one shared PCA basis.

    Uses the dual Gram matrix, so the feature dimension can be much larger than
    the number of sampled images. A single basis is fitted to the concatenated
    states for each layer; no condition gets its own PCA fit.
    """
    output_path = Path(output_path)
    scores: dict[str, np.ndarray] = {}
    with np.load(activation_archive, allow_pickle=False) as archive:
        sample_ids = archive["sample_ids"].astype(np.int64)
        labels = archive["labels"].astype(np.int64)
        condition_names = [
            str(value) for value in archive.files if str(value).endswith("__input")
        ]
        conditions = ["clean"] + [
            name.removesuffix("__input")
            for name in condition_names
            if not name.startswith("clean__")
        ]
        for layer in LAYER_NAMES:
            state_arrays = [
                archive[f"{condition}__{layer}"].astype(np.float32).reshape(
                    len(sample_ids), -1
                )
                for condition in conditions
            ]
            stacked = np.concatenate(state_arrays, axis=0)
            mean = stacked.mean(axis=0, keepdims=True)
            centered = stacked - mean
            gram = centered @ centered.T
            eigenvalues, eigenvectors = np.linalg.eigh(gram)
            order = np.argsort(eigenvalues)[::-1][:2]
            top_values = np.maximum(eigenvalues[order], 0.0)
            projected = eigenvectors[:, order] * np.sqrt(top_values)[None, :]
            projected_states = projected.reshape(len(conditions), len(sample_ids), 2)
            for index, condition in enumerate(conditions):
                scores[f"representations__{condition}__{layer}"] = projected_states[
                    index
                ].astype(np.float32)

            shift_conditions = conditions[1:]
            shifts = np.concatenate(
                [state_arrays[index] - state_arrays[0] for index in range(1, len(state_arrays))],
                axis=0,
            )
            shift_centered = shifts - shifts.mean(axis=0, keepdims=True)
            shift_gram = shift_centered @ shift_centered.T
            shift_values, shift_vectors = np.linalg.eigh(shift_gram)
            shift_order = np.argsort(shift_values)[::-1][:2]
            top_shift_values = np.maximum(shift_values[shift_order], 0.0)
            shift_projected = shift_vectors[:, shift_order] * np.sqrt(
                top_shift_values
            )[None, :]
            shift_projected = shift_projected.reshape(
                len(shift_conditions), len(sample_ids), 2
            )
            for index, condition in enumerate(shift_conditions):
                scores[f"shifts__{condition}__{layer}"] = shift_projected[index].astype(
                    np.float32
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        sample_ids=sample_ids,
        labels=labels,
        conditions=np.asarray(conditions),
        layers=np.asarray(LAYER_NAMES),
        **scores,
    )
    return output_path
