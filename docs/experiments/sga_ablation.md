# SGA/SPGD dataset-size ablation

Status (2026-12-04): **all six CUDA runs completed, downloaded and verified;
Pod stopped (EXITED)**. The user authorized a $3 total ceiling, including staging,
smoke, training and new storage. The existing RTX 4090 Pod ran from
2026-12-03 23:24:36 UTC until stop confirmation at 2026-12-04 00:39:37 UTC:
about 75 minutes, conservatively **$1.113 GPU compute** at $0.89/hour.
Container-disk billing is additional and small; the billing API has posted only
a partial $0.24538 so far, **not the final session total**. The overall estimate
is about $1.1–1.2, below $3. No new persistent/network volumes were created.
See the [budget receipt](../../outputs/uap_ablation/budget_receipt.json).

CUDA smoke passed for SGA (20 outer / 2000 backward / 20K gradient-images,
4.64 seconds training) and SPGD (20 outer / 20 backward / 5K gradient-images,
0.60 seconds training). The state hash remained unchanged. Source and weights
hashes matched the local inputs after excluding archive-generated AppleDouble
`._*.py` metadata from the comparison. The raw protocol hash includes those
non-executed files; the exact deployed source snapshot and a normalized source
manifest are retained for reproducible resume. Both compute budgets fit the measured
$3 envelope and were frozen on GPU before any main training/test evaluation.
The serial queue completed at 00:37:48 UTC. Its 9000-second job timeout was not
needed. Compute was stopped explicitly **after** checksum and local UAP checks.
The previous pilot and geometric results are unchanged.

## Algorithm audit

Sources: [paper, Algorithm 1 and experimental setup](https://arxiv.org/html/2308.06015v1),
[official SGA code](https://github.com/liuxuannan/Stochastic-Gradient-Aggregation/blob/main/attacks_sga.py),
[official launch parameters](https://github.com/liuxuannan/Stochastic-Gradient-Aggregation/blob/main/imagenet_attack.py).
Retrieved 2026-12-04; upstream main was inspected, not vendored.

The project already implemented the important SGA structure: inner perturbation
trajectory, accumulation of **raw** gradients, then one sign/projection update
of the original outer perturbation. It was not ordinary batch accumulation.
Pseudo-labels, clipped CE, ascent sign, pixel clipping, L-infinity projection,
zero initialization and non-momentum updates agree with the selected reference
variant.

The pilot used shuffled partitions, including a short final microbatch. The
reference independently samples a fresh subset without replacement *within*
each inner batch; samples may recur across steps. Its count is
`floor(inner_epochs * outer_batch / inner_batch)`. This affects both the path
and gradient counts. `SGA(sampling="shuffled")` remains the default to preserve
the pilot; **new configurations use `sampling="independent"`**. Torch and NumPy
produce different seeded sequences but the same subset sampling distribution.
The reference differentiates replicated per-image perturbations, then averages;
the shared-delta gradient differs by a positive constant for fixed microbatch
size, leaving both sign updates unchanged. No momentum or learning-rate
schedule is used.

New CIFAR-10 protocol: outer batch 250, inner batch 10, four rounds = 100 inner
updates per SGA outer update; inner and outer step `0.1 * (8/255)`; CE clipped
at beta 9; zero initialization; seed 42. The paper's ImageNet models and
`10/255` budget are **not** claimed as a direct reproduction. We preserve the
project's ResNet-18, normalization, clipping and **8/255** constraint.

`step()` exposes the existing algorithms for accounting/checkpointing; `fit()`
still uses those same steps. A regression test compares the legacy SGA update
bit-for-bit against its previous equations and sampling order.

## Metrics correction

Previously `scripts/run_experiment.py` assigned `fooling_rate = ASR`, and the
pilot report used that convention. Historical CSV/JSON files were not edited.
New FR is the fraction of **all** changed predictions; ASR is failures among
clean-correct examples. Error rate is not either of these metrics. Class ASR,
prediction histograms, L1/L2/L-infinity/RMS and loss are saved separately.

## Splits and the 50K boundary

`outputs/uap_ablation/indices` contains balanced, nested 5K/10K/25K/50K IDs and
a fixed stratified 5K validation split. The first three training sets exclude
validation. The 50K set is the complete train split, so it includes those IDs.
Its overlapping monitor is explicitly flagged, **never used to select the
checkpoint or stop training**. Its "best" UAP is the last predeclared-budget
checkpoint. For smaller sets best selection uses disjoint validation FR.

The old 5K IDs can be reconstructed from the saved random-split configuration,
but historical IDs were not saved, so their exact identity is not independently
verified. Reconstruction and class counts are saved. The new 5K is intentionally
balanced (500/class), unlike that unstratified pilot subset; overlap is recorded.
The pilot SPGD is therefore **not** substituted for the new matched 5K run.

## Frozen compute budgets

All six runs use the same clipped-pseudo-label CE and epsilon. Fixed compute is
**1,000,000 gradient-image evaluations**; extended training continues the same
UAP to **4,000,000**. SGA uses 1000 gradient-images and 100 backwards per outer
update; SPGD uses 250 and one backward. Equal gradient-image counts are not
equal time or backward counts; both are explicitly logged.

| Method | Fixed outer updates | Extended outer updates | Extended epochs, 5K / 50K |
|---|---:|---:|---:|
| SGA | 1000 | 4000 | 200 / 20 |
| SPGD | 4000 | 16000 | 800 / 80 |

Evaluation interval: 100K gradient-images. Training FR during optimization uses
a fixed, saved 1000-image monitor, **not the full train set**; full final train
FR is computed in the evaluate action. Fifty-thousand-image runs require a
frozen protocol supported by a successful CUDA smoke test. Test is opened only
by `evaluate`, after checkpoint selection. It has already been repeatedly
analyzed and is **not an independent research holdout**.

## Commands

Use the project environment, e.g. `uv sync`. Existing dependencies suffice.

```bash
uv run python -m scripts.run_uap_ablation prepare --config configs/ablation/sga_5k.yaml
uv run python -m scripts.run_uap_ablation smoke --config configs/ablation/sga_5k.yaml --device cuda --run-dir outputs/uap_ablation/gpu_smoke
uv run python -m scripts.run_uap_ablation freeze --config configs/ablation/sga_5k.yaml --run-dir outputs/uap_ablation/gpu_smoke
uv run python -m scripts.run_uap_ablation train --config configs/ablation/sga_5k.yaml
```

Continue with SGA-50K, SPGD-5K, SPGD-50K, SGA-10K, SGA-25K **serially**.
Resume with the same action/config and `--resume <run-directory>`. SIGTERM and
SIGINT request a graceful stop after the current outer update. The checkpoint
stores delta, sampler order/cursor, inner/sampler/global RNG states, compute
counters, history and source/config identity. Replacement is atomic. Hard-kill
recovery uses the last completed checkpoint. Use `--stop-after-updates 1` for
a deliberate resume check. No optimizer state is missing: updates are sign PGD.

After all configurations/budgets are frozen and training is complete:

```bash
uv run python -m scripts.run_uap_ablation evaluate --config configs/ablation/sga_5k.yaml --run-dir <run-directory>
```

This writes checkpoint-specific test metrics, class metrics, prediction counts,
full final train metrics and a combined summary under the ablation output root.
`perturbation.pt`, `best_perturbation.pt` and `fixed_perturbation.pt` are plain
CPU tensors compatible with `load_uap`. `checkpoint.pt` is the resume state.

## Verified locally

- Six focused tests passed: legacy SGA regression, independent-sampling counts,
  inner RNG resume, nested stratification, correct FR/ASR, SPGD counters and
  relative/absolute summary-path deduplication.
- Real ResNet-18 CPU smoke: 2 outer / 200 inner / 200 backward updates;
  2000 gradient-images; nonzero gradients and perturbation; weights unchanged.
- Final smoke L-infinity was 0.00627451, below 8/255. Its validation FR was 0
  after just two updates; this is a plumbing test, **not a trained baseline**.
- Stop after update 1, reload checkpoint, finish update 2: final delta is
  **bitwise identical** to the uninterrupted smoke run.
- Both CUDA smokes passed, then all six main runs reached 4M gradient-images.
- SHA256 matched for all 149 downloaded files. All 18 main UAPs loaded through
  `load_uap`; all six final UAPs matched their resume checkpoints exactly.
  The verifier checked model/source/weights identities, compute counters,
  saved indices, epsilon and all 12 comparison rows against per-run summaries.
  See [verification receipt](../../outputs/uap_ablation/local_verification.json).

## GPU results

All rows use the same CIFAR-10 ResNet-18 (clean test accuracy **93.07%**),
epsilon **8/255**, seed 42, and the frozen protocol. Test has 10,000 images.
FR and ASR below are percentages. These are **fixed-budget/final-budget** UAPs,
not checkpoints selected by test performance.

| Method | Train N | Test FR, 1M | Test FR, 4M | Test ASR, 4M | Training seconds, 4M | Peak allocated MiB |
|---|---:|---:|---:|---:|---:|---:|
| SGA | 5,000 | 42.45 | 42.38 | 40.25 | 851.27 | 331.88 |
| SGA | 10,000 | 39.48 | 39.97 | 37.61 | 847.44 | 331.88 |
| SGA | 25,000 | 38.77 | 38.77 | 36.40 | 851.70 | 331.88 |
| SGA | 50,000 | 41.77 | 41.74 | 39.51 | 855.20 | 331.88 |
| SPGD | 5,000 | 39.04 | 39.03 | 36.71 | 253.97 | 510.31 |
| SPGD | 50,000 | 38.87 | 39.38 | 37.08 | 254.23 | 510.31 |

Training seconds exclude validation, model/data setup and transfers; total Pod
wall time includes them. PyTorch peak allocated memory is not nvidia-smi total
memory usage. SGA uses 4000 outer / 400K inner / 400K backward updates for 4M
gradient-images; SPGD uses 16000 outer / 0 inner / 16000 backward updates.
SGA's extended epochs are 200/100/40/20 for 5K/10K/25K/50K; SPGD's are 800/80.

Final norms (all L-infinity values are 8/255 within float32 rounding):

| Method / N | L1 | L2 | RMS |
|---|---:|---:|---:|
| SGA / 5K | 92.81883 | 1.68657 | 0.03042935 |
| SGA / 10K | 93.95138 | 1.70183 | 0.03070475 |
| SGA / 25K | 93.40236 | 1.69537 | 0.03058824 |
| SGA / 50K | 92.40157 | 1.68368 | 0.03037724 |
| SPGD / 5K | 93.93255 | 1.70374 | 0.03073927 |
| SPGD / 50K | 93.63452 | 1.70069 | 0.03068414 |

Observations, limited to this single seed/protocol:

- At matched gradient-image counts, SGA beats SPGD by about 3.35 percentage
  points on 5K and 2.36 on 50K at 4M, but takes about 3.35 times as long.
- Going from 1M to 4M barely changes most test FR values (largest increase:
  +0.51 points for SPGD-50K, +0.49 for SGA-10K). Training longer alone did not
  deliver a substantial gain here.
- Dataset-size scaling is **not monotonic**: SGA-5K is stronger than the other
  SGA final-budget UAPs in this one realization. This does not establish that
  5K is generally optimal; there are no multi-seed confidence intervals.
- The attained prediction basins differ: SGA-5K/50K put 48.90%/48.09% of test
  predictions in class 4; SGA-10K/25K and SPGD-5K/50K put
  45.49%/43.99%/44.28%/44.49% in class 6. This is a useful diagnostic of the
  UAP behavior, not proof of why optimization chose those solutions.
- Validation-selected UAPs are retained separately. Their test FRs are
  42.30% (SGA-5K), 39.91% (SGA-10K), 39.00% (SGA-25K), 39.03% (SPGD-5K).
  For 50K, the "best" file is deliberately the final-budget UAP. No selection
  was made using test metrics. The reused test split is not an independent
  research holdout.

## Artifacts, provenance and shutdown

- [Combined summary: 12 rows, no duplicates](../../outputs/uap_ablation/summary.csv).
- [All run artifacts](../../outputs/uap_ablation): each method/size directory
  contains `gpu_20261204_budget3` with config, metadata, three plain UAP tensors,
  checkpoint/RNG state, history, train/validation IDs, global/class metrics,
  prediction histograms and logs. Existing experiments were not overwritten.
- [Frozen protocol](../../outputs/uap_ablation/protocol_frozen.json),
  [deployment/package manifest](../../outputs/uap_ablation/gpu_deployment.json),
  [SHA256 manifest](../../outputs/uap_ablation/download_sha256.json),
  [exact deployed source](../../outputs/uap_ablation/gpu_source_snapshot.tgz).
- The model state SHA256 remained
  `0d8d48642d121ecd4655d377969c6fd01e4dfd1dd221c7d546320bac05d48192`.
  GPU used Python 3.12.3, Torch 2.8.0+cu128 on RTX 4090; exact dependency
  versions are in the deployment manifest.
- Archive-generated `._*.py` AppleDouble metadata affected the raw source
  fingerprint, not executed code. Normalized source bytes matched the local
  files before training. Use the retained source snapshot for exact checkpoint
  resume rather than assuming an edited working tree has the frozen hash.
- After all GPU work stopped, the local runner's summary path collection was
  fixed to resolve paths before deduplication, with a regression test. The
  downloaded combined CSV was rebuilt from exactly six unique per-run CSVs
  **before** its SHA256 manifest was created. Training code and parameters were
  not changed during the six-run queue. That post-processing-only local fix
  changes the current runner's source hash; the original training source is
  preserved in the snapshot.
- `common-adv-baselines-4090` was stopped after local verification; EXITED
  confirmed. The other existing Pod stayed EXITED after a failed capacity
  start; its temporary port configuration change was reverted. No active GPU
  jobs, duplicate Pods or new paid storage volumes remain. The temporary task
  SSH key was removed. The container disk was discarded only after outputs
  were backed up; original dataset/weights and the source snapshot are local.
- Billing is still partial. The [receipt](../../outputs/uap_ablation/budget_receipt.json)
  records the tariff/time estimate separately from posted charges, rather than
  presenting an incomplete billing amount as the total. No commits or pushes.
