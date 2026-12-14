# MLP & Random Noise Mask Baseline

## Protocol

This experiment does not optimize perturbations. Its fixed Random Sign `noise_mask`
tensors are shared by every classifier and every image. Images are clipped in
raw [0, 1] pixel space **before** the existing classifier normalization wrapper.

- Logistic Regression: Flatten → Linear(3072, 10).
- MLP: Flatten → Linear(3072, 512) → ReLU → Linear(512, 128) → ReLU → Linear(128, 10).
- Cross-Entropy, Adam (default betas/eps, weight_decay=0), lr=0.001, batch size 128,
  30 epochs, model seeds 42–46. No scheduler, BatchNorm or Dropout.
- Fixed stratified split of official train: 45,000 train / 5,000 validation,
  split seed 2026. Learning-curve sizes: 4,500 / 11,250 / 22,500 / 45,000;
  class-stratified nested prefixes. All models share the same validation IDs.
- Best checkpoint: highest validation accuracy; earliest exact tie. No test
  evaluation, test-based early stopping or test-based parameter selection.
- Mask seeds 1042–1046; `epsilon * torch.randn(1, 3, 32, 32,
  generator=generator).sign()`, epsilon=8/255. Masks are generated on CPU and
  saved as tensors. Every coordinate has magnitude epsilon: L∞=8/255 and
  L2=(8/255)√3072 ≈ 1.738843 (before image clipping).
- Augmentations: per-image random crop (32, zero padding 4), horizontal flip
  p=0.5, independent per-image Gaussian sigma=0.02 and clipping; `all` applies
  crop → flip → Gaussian. Augmentation RNG is separate from minibatch ordering.
- Float32, deterministic algorithms, TF32 disabled. Exact bitwise reproduction
  across PyTorch versions, hardware and platforms is not claimed. Environment
  versions and source/checkpoint SHA256 are recorded.

There are **45 unique trainings**: 5 LR + 5 baseline MLP + 15 additional
learning-curve MLP + 20 additional augmentation MLP. The same five baseline MLP
checkpoints serve the 100%-data and no-augmentation control conditions.
An existing ResNet-18 is loaded through the project model API without retraining.

## Run

From the repository root with this project's Python environment:

```bash
python -m scripts.run_mlp_noise_baseline evaluate --device cpu \
  --reuse-training-root outputs/mlp_noise_baseline \
  --output-root outputs/mlp_noise_baseline_random_sign
python -m scripts.analyze_mlp_noise_baseline
python -m scripts.analyze_mlp_noise_baseline --verify-only
```

Defaults use the existing `data/CIFAR10` and
`data/weights/pretrained/resnet18.pt`; downloads are off. Override with
`--data-root`, `--resnet-weights`, `--output-root`. Use a separate output root
when changing code/protocol. A source/config mismatch aborts instead of silently
mixing results. `--reuse-training-root` is accepted only with `evaluate`: it
verifies the original manifest and copies the original checkpoints, histories
and split IDs byte-for-byte, keeping their original training protocol hashes.
The new evaluation has its own config hash linked to the preserved training
config and manifest. No training or smoke action is needed for this rerun.

For the original training series, the smoke trained one full-size epoch for LR and each MLP augmentation recipe,
reloads the checkpoints and evaluates all five masks on 100 **validation**
examples. It never loads official test. Its weighted timing estimate covers
the 45 × 30-epoch series but excludes setup, transfer and final inference.

Training data are cached as raw pixel tensors in device memory. This avoids
repeated image decoding without changing minibatches, sample counts or updates.
GPU memory requirement is comfortably below 16 GB for these architectures.

## Metrics and variability

- `FR = mean(perturbed_prediction != clean_prediction)` on **all** test images.
- `ASR = count(clean correct AND perturbed wrong) / count(clean correct)`.
  ASR is undefined (blank/NaN) when there are no eligible clean-correct images.
- Classwise metrics group by **ground-truth class**, with their own denominators.
- All raw CSV metrics are fractions in [0, 1]; report/figures show percentages.
- Primary LR/MLP `mean ± std`: average masks within each model seed, then mean
  and sample SD (ddof=1) across the five model seeds. Clean ACC is not replicated
  five times when estimating its between-model variability.
- Also save SD of the five mask means, RMS within-model mask SD, and descriptive
  crossed-cell SD. The latter is not uncertainty from 25 independent trainings.
  The crossed factors are shared; these SDs are not independent additive
  variance components, standard errors or confidence intervals.
- ResNet-18 uses one checkpoint: `std` is only across masks. Its Clean ACC is
  shown as a single measurement without `±`, not as a mean across independent
  training runs. The saved checkpoint scored 93.070% (9,307 / 10,000 test images).

## Analysis without retraining

Open [the analysis notebook](../../public/baseline/mlp_noise_baseline.ipynb), or
rerun `scripts.analyze_mlp_noise_baseline`. Analysis reads saved predictions and
checkpoints; it never trains or runs classifier inference. Local CIFAR10 test
images are only read to illustrate examples. There are six compact figures:
two learning curves, paired confusion matrices, classwise FR, augmentation
comparison and a single example grid. Confusion matrices aggregate five MLP
seeds (clean) and five seeds × five masks (perturbed); their plotted rows are
normalized. Raw counts and denominators are saved separately.

Examples use the predeclared seed 42 and the first two test IDs satisfying each
condition: clean-correct then wrong under a mask, already wrong on clean, and
correct on clean and under all five masks. The first failing mask is shown for
the first category; the other categories show mask 1042. Selection IDs are saved.

Current Random Sign outputs under `outputs/mlp_noise_baseline_random_sign/`:

- `checkpoints/`, `runs/`, `noise_masks/`, `indices/`, `predictions/`;
- `training_history.csv`, `baseline_summary.csv`, `learning_curve.csv`,
  `augmentation_summary.csv`, `classwise_metrics.csv`, `classwise_summary.csv`;
- `evaluation_combinations.csv`, `variability_summary.csv`, `comparison_table.csv`;
- `config.json`, environment snapshots, `manifest.json`, `integrity_checks.json`;
- `training_config.json`, `training_manifest.json` (unchanged training provenance);
- `report.html`, `report_answers.json`, `figures/`, `confusion_matrices.npz`.

The manifest records relative paths, byte counts and SHA256. Verification checks
45 complete histories and validation-best checkpoints, source protocol hashes,
five bounded distinct masks, exact split IDs, consistent labels and mask ordering,
46 evaluated models, 230 model-mask combinations and 2,300 classwise rows.
After RunPod execution, copy results and checkpoints locally and verify the
remote manifest **before** stopping compute. Persistent disk can continue billing
while compute is stopped; do not delete stored results before verified transfer.

Results describe these configurations, seeds and five random masks. They neither
establish worst-case robustness nor isolate an architectural causal effect from
ResNet's different pretraining budget. Correlations of four learning-curve means
are descriptive, not evidence that accuracy causes sensitivity.

## Recorded execution: 2026-12-14

The full series completed on one RunPod RTX A4000 (Secure Cloud, $0.25/hour).
The 45 full training runs took approximately 34 minutes 45 seconds. Both smoke
and the seven invariant tests passed; the official test was opened only after
all training finished. Results and all 45 best checkpoints were downloaded,
their archive SHA256 and internal manifest verified, and compute stopped.

The recorded container image was
`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, with an isolated environment
inheriting its installed PyTorch: torch 2.8.0+cu128, torchvision 0.23.0+cu128,
NumPy 2.1.2, pandas 2.2.3, matplotlib 3.10.1 and tqdm 4.67.1. Use the recorded
environment for version-matched reproduction rather than assuming a fresh
installation of the project's current dependencies is bitwise identical.

See [package versions](../../outputs/mlp_noise_baseline/packages.json),
[training environment](../../outputs/mlp_noise_baseline/environment_train.json),
[download verification](../../outputs/mlp_noise_baseline/download_verification.json),
and [RunPod execution metadata](../../outputs/mlp_noise_baseline/runpod_execution.json).
The analysis notebook was
also executed locally, rebuilding the report
without classifier training or inference. Persistent RunPod disks were retained.

## Random Sign reevaluation: 2026-12-15

Only the evaluation mask distribution changed. Gaussian augmentation during
training (sigma=0.02), all 45 trained LR/MLP models, the existing ResNet-18,
split IDs, and the complete 10,000-image official test remain unchanged.
The five masks are shared across all 46 checkpoints: 230 model-mask evaluations.
Metrics, their existing SD aggregation, tables and the same six figures are
rebuilt; there are no new training runs, experiment configurations or plots.

Original Gaussian results remain untouched under
[`outputs/mlp_noise_baseline/`](../../outputs/mlp_noise_baseline/).
The pre-change public notebook, documentation and source files are separately
preserved under
[`outputs/mlp_noise_baseline_gaussian_snapshot/`](../../outputs/mlp_noise_baseline_gaussian_snapshot/).
Their old Gaussian masks had L2≈0.448–0.499 even though their L∞ was also 8/255;
Random Sign saturates every coordinate, so this is not an equal-L2 comparison.
After clipping at pixel boundaries, the effective perturbation can be smaller.

Reevaluation uses local CPU float32 with deterministic algorithms; see
[evaluation environment](../../outputs/mlp_noise_baseline_random_sign/environment_evaluate.json).
Clean predictions are recomputed as part of paired FR/ASR evaluation; the
comparison against the original predictions is recorded alongside the results.
Only `mlp_100_flip_seed45` differs on one clean test prediction; all baseline
LR/MLP and ResNet-18 clean predictions match the original run exactly. This
single numerical difference is retained rather than replacing recomputed
predictions with the old ones. See
[reevaluation checks](../../outputs/mlp_noise_baseline_random_sign/reevaluation_checks.json).
This does not claim bitwise portability between the original CUDA/PyTorch 2.8
execution and the current CPU/PyTorch environment.

Updated results: [comparison table](../../outputs/mlp_noise_baseline_random_sign/comparison_table.csv),
[report](../../outputs/mlp_noise_baseline_random_sign/report.html),
[mask norms](../../outputs/mlp_noise_baseline_random_sign/noise_masks/norms.csv).
