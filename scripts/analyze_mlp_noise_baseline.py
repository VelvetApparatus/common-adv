"""Rebuild metrics, figures and the report from saved predictions; no training.

python -m scripts.analyze_mlp_noise_baseline
python -m scripts.analyze_mlp_noise_baseline --verify-only
"""

import argparse
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config.dataset import DatasetConfig
from src.dataset.api import get_dataset
from src.experimental.mlp_noise_baseline import (
    METRICS, MASK_SEEDS, prediction_tables, run_id, sha256,
    stratified_indices, summarize_crossed, write_json,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "outputs/mlp_noise_baseline_random_sign"
CLASS_NAMES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def load_predictions(root):
    rows, class_rows, saved = [], [], {}
    config = json.loads((root / "config.json").read_text())
    expected = {run_id(run) for run in config["runs"]} | {"resnet18_existing"}
    paths = list((root / "predictions").glob("*.npz"))
    if {p.stem for p in paths} != expected:
        raise ValueError("Missing or unexpected evaluated checkpoints")
    reference_labels = None
    for path in sorted(paths):
        with np.load(path) as arrays:
            data = {key: arrays[key] for key in arrays.files}
        info = json.loads(str(data["info"]))
        if str(data["protocol_hash"]) != sha256(root / "config.json"):
            raise ValueError("Prediction protocol mismatch")
        if data["clean"].shape != (10000,) or data["perturbed"].shape != (5, 10000):
            raise ValueError("Incorrect prediction dimensions")
        np.testing.assert_array_equal(data["mask_seeds"], MASK_SEEDS)
        if reference_labels is None:
            reference_labels = data["labels"]
        np.testing.assert_array_equal(data["labels"], reference_labels)
        if np.bincount(data["labels"], minlength=10).tolist() != [1000] * 10:
            raise ValueError("Not the complete class-balanced official CIFAR10 test")
        for key in ("clean", "perturbed"):
            if not np.issubdtype(data[key].dtype, np.integer) or not ((data[key] >= 0) & (data[key] < 10)).all():
                raise ValueError("Invalid predicted classes")
        metric_rows, per_class = prediction_tables(data["clean"], data["perturbed"], data["labels"], info)
        rows.extend(metric_rows)
        class_rows.extend(per_class)
        saved[path.stem] = data
    return pd.DataFrame(rows), pd.DataFrame(class_rows), saved


def verify_results(root, verify_manifest=False):
    root = Path(root)
    config = json.loads((root / "config.json").read_text())
    protocol_hash = sha256(root / "config.json")
    training_hash = config.get("training_protocol_hash", protocol_hash)
    if "training_protocol_hash" in config:
        if sha256(root / "training_config.json") != training_hash:
            raise ValueError("Original training protocol checksum mismatch")
        original = json.loads((root / "training_config.json").read_text())
        for key in original:
            if key not in ("noise_mask", "source_sha256") and config[key] != original[key]:
                raise ValueError(f"Training/test protocol changed: {key}")
        manifest = json.loads((root / "training_manifest.json").read_text())
        for name, metadata in manifest["files"].items():
            if name.startswith(("checkpoints/", "runs/", "indices/")):
                if sha256(root / name) != metadata["sha256"]:
                    raise ValueError(f"Reused training file changed: {name}")
    if len(config["runs"]) != 45:
        raise ValueError("Expected 45 independent model trainings")
    if verify_manifest:
        manifest = json.loads((root / "manifest.json").read_text())
        for name, metadata in manifest["files"].items():
            path = root / name
            if not path.is_file() or path.stat().st_size != metadata["bytes"] or sha256(path) != metadata["sha256"]:
                raise ValueError(f"Integrity failure: {name}")
    for name in ("training_complete.json", "evaluation_complete.json"):
        expected_hash = training_hash if name == "training_complete.json" else protocol_hash
        if json.loads((root / name).read_text())["protocol_hash"] != expected_hash:
            raise ValueError(f"Protocol mismatch in {name}")
    labels = np.load(root / "indices/train_targets.npy")
    if len(labels) != 50000:
        raise ValueError("Expected complete CIFAR10 training pool")
    for name, expected in stratified_indices(labels).items():
        np.testing.assert_array_equal(np.load(root / "indices" / f"{name}.npy"), expected)
    masks = []
    for seed in MASK_SEEDS:
        mask = torch.load(root / "noise_masks" / f"noise_mask_seed{seed}.pt", weights_only=True)
        if mask.shape != (1, 3, 32, 32) or not torch.isfinite(mask).all():
            raise ValueError("Invalid noise mask")
        if not np.isclose(float(mask.abs().max()), 8 / 255, rtol=0, atol=1e-8):
            raise ValueError("Noise mask norm mismatch")
        if config["noise_mask"] == "epsilon * sign(randn)":
            if not torch.all(mask.abs() == torch.tensor(8 / 255)):
                raise ValueError("Random Sign coordinates must all have magnitude epsilon")
            if not np.isclose(float(mask.double().norm()), (8 / 255) * np.sqrt(3072)):
                raise ValueError("Random Sign L2 norm mismatch")
            from src.experimental.mlp_noise_baseline import generate_noise_mask
            expected = generate_noise_mask(8 / 255, torch.Generator().manual_seed(seed))
            torch.testing.assert_close(mask, expected, rtol=0, atol=0)
        masks.append(mask)
    if len({mask.numpy().tobytes() for mask in masks}) != 5:
        raise ValueError("Duplicate noise masks")
    for run in config["runs"]:
        name = run_id(run)
        checkpoint = root / "checkpoints" / f"{name}.pt"
        metadata = json.loads((root / "runs" / name / "complete.json").read_text())
        history_path = root / "runs" / name / "history.csv"
        history = pd.read_csv(history_path)
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if (metadata["protocol_hash"] != training_hash or state["protocol_hash"] != training_hash
                or metadata["run"] != run or state["run"] != run):
            raise ValueError(f"Run provenance mismatch: {name}")
        if sha256(checkpoint) != metadata["checkpoint_sha256"] or sha256(history_path) != metadata["history_sha256"]:
            raise ValueError(f"Run checksum mismatch: {name}")
        if len(history) != 30 or history.epoch.tolist() != list(range(1, 31)):
            raise ValueError(f"Incomplete history: {name}")
        best = history.loc[history.validation_accuracy.idxmax()]
        if state["best_epoch"] != best.epoch or not np.isclose(state["validation_accuracy"], best.validation_accuracy):
            raise ValueError(f"Checkpoint is not earliest best validation epoch: {name}")
    table, classes, predictions = load_predictions(root)
    if len(table) != 230 or len(classes) != 2300:
        raise ValueError("Incomplete crossed evaluation")
    for name, data in predictions.items():
        info = json.loads(str(data["info"]))
        expected_hash = (config["resnet18_sha256"] if name == "resnet18_existing" else
                         sha256(root / "checkpoints" / f"{name}.pt"))
        if info["checkpoint_sha256"] != expected_hash:
            raise ValueError("Prediction/checkpoint mismatch")
    histories = pd.concat([pd.read_csv(root / "runs" / run_id(r) / "history.csv") for r in config["runs"]],
                          ignore_index=True)
    pd.testing.assert_frame_equal(pd.read_csv(root / "training_history.csv"), histories)
    return dict(passed=True, unique_trainings=45, best_checkpoints=45, history_rows=len(histories),
                evaluated_models=46, combinations=230, masks=5, test_examples=10000,
                stratified_nested_disjoint=True, resnet_retrained=False,
                protocol_hash=protocol_hash, manifest_verified=verify_manifest)


def write_manifest(root):
    files = {}
    for path in sorted(root.rglob("*")):
        if (not path.is_file() or path.name in ("manifest.json", "integrity_checks.json")
                or path.suffix in (".tmp", ".log") or "smoke" in path.relative_to(root).parts):
            continue
        files[str(path.relative_to(root))] = dict(bytes=path.stat().st_size, sha256=sha256(path))
    write_json(root / "manifest.json", dict(algorithm="sha256", files=files))


def plot_results(root, summary, table, classes, predictions, data_root):
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    curve = summary[(summary.architecture == "mlp") & (summary.augmentation == "baseline")].sort_values("fraction")
    x = curve.fraction * 45000
    for filename, metrics, ylabel in (
        ("learning_accuracy", ["Clean_ACC", "Perturbed_ACC"], "Accuracy (%)"),
        ("learning_fr", ["FR"], "Fooling rate (%)"),
    ):
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for metric in metrics:
            ax.errorbar(x, curve[f"{metric}_mean"] * 100, yerr=curve[f"{metric}_std"] * 100,
                        marker="o", capsize=4, label=metric.replace("_", " "))
        ax.set(xlabel="Training examples (validation excluded)", ylabel=ylabel,
               title="MLP: mean ± model-seed SD, masks averaged")
        ax.set_xticks(x, [f"{n:,}\n({p:.0%})" for n, p in zip(x.astype(int), curve.fraction)])
        ax.grid(alpha=0.2)
        ax.legend()
        fig.savefig(folder / f"{filename}.png", dpi=160)
        plt.close(fig)
    baseline = [data for name, data in predictions.items() if name.startswith("mlp_100_baseline_")]
    matrices = [np.zeros((10, 10), dtype=np.int64) for _ in range(2)]
    for data in baseline:
        matrices[0] += np.bincount(10 * data["labels"] + data["clean"], minlength=100).reshape(10, 10)
        for after in data["perturbed"]:
            matrices[1] += np.bincount(10 * data["labels"] + after, minlength=100).reshape(10, 10)
    np.savez_compressed(root / "confusion_matrices.npz", clean=matrices[0], perturbed=matrices[1],
                        clean_observations=50000, perturbed_observations=250000)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, matrix, title in zip(axes, matrices, ["Clean · 5 model seeds", "Noise masks · 5 seeds × 5 masks"]):
        normalized = matrix / matrix.sum(1, keepdims=True)
        image = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        ax.set(xticks=range(10), yticks=range(10), xticklabels=CLASS_NAMES,
               yticklabels=CLASS_NAMES, xlabel="Prediction", ylabel="True class", title=title)
        ax.tick_params(axis="x", labelrotation=60)
        for i in range(10):
            for j in range(10):
                if normalized[i, j] >= 0.02:
                    ax.text(j, i, f"{normalized[i, j]:.0%}", ha="center", va="center", fontsize=7,
                            color="white" if normalized[i, j] > 0.5 else "black")
    fig.colorbar(image, ax=axes, label="Row fraction", shrink=0.8)
    fig.savefig(folder / "confusion_matrices.png", dpi=160)
    plt.close(fig)
    chosen = classes[(classes.architecture == "mlp") & (classes.fraction == 1) & (classes.augmentation == "baseline")]
    per_model = chosen.groupby(["class_id", "seed"]).FR.mean().unstack("seed")
    means = per_model.mean(axis=1)
    order = means.sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.bar(range(10), means.loc[order] * 100, yerr=per_model.std(axis=1).loc[order] * 100, capsize=3)
    ax.set(xticks=range(10), xticklabels=[CLASS_NAMES[i] for i in order], ylabel="FR (%)",
           title="Baseline MLP: classwise FR · mean ± model-seed SD")
    ax.tick_params(axis="x", labelrotation=35)
    fig.savefig(folder / "classwise_fr.png", dpi=160)
    plt.close(fig)
    aug = summary[(summary.architecture == "mlp") & (summary.fraction == 1)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, metric in zip(axes, ("Clean_ACC", "FR")):
        ax.bar(aug.augmentation, aug[f"{metric}_mean"] * 100,
               yerr=aug[f"{metric}_std"] * 100, capsize=3)
        ax.set(ylabel=f"{metric.replace('_', ' ')} (%)", title="Mean ± model-seed SD")
        ax.tick_params(axis="x", labelrotation=25)
    fig.savefig(folder / "augmentations.png", dpi=160)
    plt.close(fig)
    # Predeclared model seed and first available test IDs: do not select a flattering seed.
    data = predictions["mlp_100_baseline_seed42"]
    labels, clean, perturbed = data["labels"], data["clean"], data["perturbed"]
    correct = clean == labels
    conditions = [correct & (perturbed != labels).any(0), ~correct,
                  correct & (perturbed == labels).all(0)]
    names = ["Clean correct → wrong with mask", "Already wrong before mask", "Correct under all 5 masks"]
    dataset = get_dataset(DatasetConfig(name="cifar10", root_dir=str(data_root), train=False,
                                       augment=False, download=False))
    np.testing.assert_array_equal(labels, dataset.targets)
    masks = [torch.load(root / "noise_masks" / f"noise_mask_seed{s}.pt", weights_only=True).numpy()[0]
             for s in MASK_SEEDS]
    fig, axes = plt.subplots(3, 4, figsize=(10, 8), layout="constrained")
    selections = []
    for row, (condition, name) in enumerate(zip(conditions, names)):
        ids = np.flatnonzero(condition)[:2]
        for pair in range(2):
            if pair >= len(ids):
                for ax in axes[row, pair * 2:pair * 2 + 2]:
                    ax.set_axis_off()
                    ax.text(0.5, 0.5, "No matching example", ha="center")
                continue
            index = int(ids[pair])
            failing = np.flatnonzero(perturbed[:, index] != labels[index])
            mask_id = int(failing[0]) if row == 0 else 0
            raw = dataset.data[index].astype(np.float32) / 255
            noisy = np.clip(raw + masks[mask_id].transpose(1, 2, 0), 0, 1)
            selections.append(dict(category=name, test_index=index, model_seed=42,
                                   mask_seed=MASK_SEEDS[mask_id], label=int(labels[index]),
                                   clean_prediction=int(clean[index]),
                                   perturbed_prediction=int(perturbed[mask_id, index])))
            for offset, image, prediction in ((0, raw, clean[index]), (1, noisy, perturbed[mask_id, index])):
                ax = axes[row, pair * 2 + offset]
                ax.imshow(image, interpolation="nearest")
                ax.set_title(f"#{index} · true {CLASS_NAMES[labels[index]]}\n"
                             f"{'Clean' if offset == 0 else 'Mask ' + str(MASK_SEEDS[mask_id])}: {CLASS_NAMES[prediction]}", fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
            axes[row, 0].set_ylabel(name, fontsize=9)
    fig.suptitle("Baseline MLP · seed 42 · first two matching test IDs in each category")
    fig.savefig(folder / "error_examples.png", dpi=160)
    plt.close(fig)
    write_json(root / "example_selection.json", selections)


def report(root, summary, table, classes):
    baseline = summary[(summary.fraction == 1) & (summary.augmentation == "baseline")].set_index("architecture")
    mlp, linear = baseline.loc["mlp"], baseline.loc["logistic_regression"]
    def value(row, key):
        return f"{row[key + '_mean'] * 100:.3f} ± {row[key + '_std'] * 100:.3f}%"
    records = []
    for architecture in ("logistic_regression", "mlp", "resnet18"):
        row = baseline.loc[architecture]
        metrics = {key: value(row, key) for key in METRICS}
        if architecture == "resnet18":
            metrics["Clean_ACC"] = f"{row.Clean_ACC_mean * 100:.3f}%"
        records.append(dict(Model=architecture, **metrics))
    comparison = pd.DataFrame(records)
    comparison.to_csv(root / "comparison_table.csv", index=False)
    learning = summary[(summary.architecture == "mlp") & (summary.augmentation == "baseline")].sort_values("fraction")
    augmentation = summary[(summary.architecture == "mlp") & (summary.fraction == 1)]
    base_classes = classes[(classes.architecture == "mlp") & (classes.fraction == 1) & (classes.augmentation == "baseline")]
    top = base_classes.groupby("class_id").FR.mean().sort_values(ascending=False).head(3)
    delta = (mlp.Clean_ACC_mean - linear.Clean_ACC_mean) * 100
    answers = [
        ("1. MLP против линейного классификатора",
         f"Clean Accuracy: MLP {value(mlp, 'Clean_ACC')}, Logistic Regression {value(linear, 'Clean_ACC')}. "
         f"Разница средних MLP − LR: {delta:+.3f} п.п. Это сравнение данного протокола, не универсальная гарантия."),
        ("2. Стабильность между seed",
         f"SD Clean Accuracy между 5 seed: MLP {mlp.Clean_ACC_model_seed_std * 100:.3f} п.п.; "
         f"LR {linear.Clean_ACC_model_seed_std * 100:.3f} п.п. "
         f"Для MLP SD средних FR по model seed = {mlp.FR_model_seed_std * 100:.3f} п.п.; "
         f"SD средних FR по mask seed = {mlp.FR_mask_mean_std * 100:.3f} п.п.; "
         f"RMS внутримодельного SD по маскам = {mlp.FR_within_model_mask_std_rms * 100:.3f} п.п. "
         "Это описательные виды разброса, не независимые компоненты дисперсии и не доверительные интервалы."),
        ("3. Объём данных, Accuracy и FR",
         "При долях " + "; ".join(f"{row.fraction:.0%}: Clean ACC {row.Clean_ACC_mean * 100:.3f}%, "
                                     f"FR {row.FR_mean * 100:.3f}%, ASR {row.ASR_mean * 100:.3f}%"
                                     for row in learning.itertuples()) + ". "
         f"Описательная корреляция четырёх средних Clean ACC и FR: "
         f"{learning.Clean_ACC_mean.corr(learning.FR_mean):.3f}. "
         "Четыре точки не доказывают причинную зависимость чувствительности от качества классификатора."),
        ("4. Аугментации",
         "; ".join(f"{row.augmentation}: Clean ACC {row.Clean_ACC_mean * 100:.3f}%, "
                   f"FR {row.FR_mean * 100:.3f}% (ΔFR к baseline "
                   f"{(row.FR_mean - mlp.FR_mean) * 100:+.3f} п.п.)" for row in augmentation.itertuples()) +
         ". Сравнение ограничено указанными конфигурациями, seed и пятью случайными масками."),
        ("5. Сравнение чувствительности архитектур",
         "; ".join(f"{name}: FR {value(baseline.loc[name], 'FR')}, ASR {value(baseline.loc[name], 'ASR')}"
                   for name in ("logistic_regression", "mlp", "resnet18")) + ". "
         f"Clean ACC существующего ResNet-18: {baseline.loc['resnet18', 'Clean_ACC_mean'] * 100:.3f}% (один checkpoint). "
         "Для ResNet-18 SD отражает только маски. Его исходные данные обучения и бюджет не выравнивались "
         "с новыми моделями; это описательное сравнение checkpoint, не изолированный эффект архитектуры."),
        ("6. Наиболее чувствительные классы baseline MLP",
         "; ".join(f"{CLASS_NAMES[int(class_id)]}: FR {fr * 100:.3f}%" for class_id, fr in top.items()) + ". "
         "Классы сгруппированы по истинной метке. Подробные Classwise FR и ASR сохранены отдельно."),
    ]
    write_json(root / "report_answers.json", [{"question": title, "answer": answer} for title, answer in answers])
    blocks = ["<!doctype html><html lang='ru'><meta charset='utf-8'><title>MLP & Random Noise Mask Baseline</title>",
              "<style>body{font:16px/1.6 system-ui;max-width:1080px;margin:40px auto;padding:0 24px;color:#17283b}"
              "table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;border-bottom:1px solid #d5dce3;text-align:left}"
              "img{max-width:100%}h1,h2{line-height:1.2}small{color:#456}</style><body>",
              "<h1>MLP & Random Noise Mask Baseline</h1>",
              f"<p>CIFAR-10 · 45 сохранённых обучений · 30 эпох · 5 model seed × 5 фиксированных noise_mask · ε = 8/255. "
              f"Маски: {html.escape(json.loads((root / 'config.json').read_text())['noise_mask'])}.</p>",
              "<p>Все метрики — проценты; ± — выборочное SD (ddof=1). Для LR/MLP сначала усредняются маски "
              "внутри seed модели, затем считается SD по пяти моделям. Для одного ResNet-18 — SD по маскам; "
              "его Clean ACC — единичная оценка без ±, а не среднее независимых запусков. "
              "FR — смена предсказания на всех test-примерах; ASR — ошибка после маски среди clean-correct.</p>",
              comparison.to_html(index=False, border=0),
              "<p>Train/validation: фиксированное стратифицированное разбиение 45 000/5 000, split seed 2026. "
              "Checkpoint выбирается только по validation accuracy. Test: 10 000 официальных изображений, "
              "конфигурации заданы заранее. Маски не оптимизировались и одинаковы для всех изображений и моделей.</p>"]
    for title, answer in answers:
        blocks.extend([f"<h2>{html.escape(title)}</h2>", f"<p>{html.escape(answer)}</p>"])
    for filename in ("learning_accuracy", "learning_fr", "augmentations", "confusion_matrices", "classwise_fr", "error_examples"):
        blocks.append(f"<img src='figures/{filename}.png' alt='{filename}'>")
    blocks.append("<h2>Ограничения</h2><p>Пять масок — малая выборка случайного шума, "
                  "не оптимизированные возмущения и не оценка worst-case robustness. "
                  "Все выводы описательные; статистическая значимость и причинность не заявляются. "
                  "Пиксельный L∞ маски равен ε; после clipping эффективное изменение изображения может быть меньше. "
                  "Сопоставление конфигураций на test не используется для выбора или повторной настройки моделей.</p></body></html>")
    (root / "report.html").write_text("\n".join(blocks))
    return comparison


def analyze(root=DEFAULT_ROOT, data_root=ROOT / "data/CIFAR10"):
    root = Path(root)
    checks = verify_results(root)
    table, classes, predictions = load_predictions(root)
    table.to_csv(root / "evaluation_combinations.csv", index=False)
    classes.to_csv(root / "classwise_metrics.csv", index=False)
    summary = summarize_crossed(table)
    summary.to_csv(root / "variability_summary.csv", index=False)
    summary[(summary.fraction == 1) & (summary.augmentation == "baseline")].to_csv(root / "baseline_summary.csv", index=False)
    summary[(summary.architecture == "mlp") & (summary.augmentation == "baseline")].sort_values("fraction").to_csv(root / "learning_curve.csv", index=False)
    summary[(summary.architecture == "mlp") & (summary.fraction == 1)].to_csv(root / "augmentation_summary.csv", index=False)
    class_model = classes.groupby(["architecture", "fraction", "augmentation", "class_id", "seed"])[["FR", "ASR"]].mean().reset_index()
    class_summary = class_model.groupby(["architecture", "fraction", "augmentation", "class_id"])[["FR", "ASR"]].agg(["mean", "std"])
    class_summary.columns = ["_".join(c) for c in class_summary.columns]
    class_summary.to_csv(root / "classwise_summary.csv")
    plot_results(root, summary, table, classes, predictions, data_root)
    comparison = report(root, summary, table, classes)
    write_json(root / "analysis_provenance.json", dict(script_sha256=sha256(Path(__file__)),
                                                      training_or_inference_run=False))
    write_manifest(root)
    checks = verify_results(root, verify_manifest=True)
    write_json(root / "integrity_checks.json", checks)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/CIFAR10")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        print(json.dumps(verify_results(args.output_root, verify_manifest=True), indent=2))
    else:
        print(analyze(args.output_root, args.data_root).to_string(index=False))


if __name__ == "__main__":
    main()
