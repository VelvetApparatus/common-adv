"""Verify a downloaded, SHA256-manifested six-run GPU ablation before Pod stop."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.adversaries.common import load_uap


def verify(root: Path, run_name: str):
    root = root.resolve()
    manifest = json.loads((root / "download_sha256.json").read_text())
    frozen = json.loads((root / "protocol_frozen.json").read_text())
    for relative, expected in manifest.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Manifest path escapes download root: {relative}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA256 mismatch: {relative}")

    rows = []
    run_summaries = []
    for method, size in (("sga", 5000), ("sga", 50000), ("spgd", 5000),
                         ("spgd", 50000), ("sga", 10000), ("sga", 25000)):
        name = f"{method}_{size // 1000}k"
        directory = root / name / run_name
        run_summaries.append(pd.read_csv(directory / "summary.csv").assign(run_dir=str(directory)))
        metadata = json.loads((directory / "metadata.json").read_text())
        metrics = json.loads((directory / "metrics.json").read_text())
        config = metadata
        assert metadata["complete"] and not metadata["smoke"], name
        assert metadata["model_state_unchanged"], name
        assert metadata["model_state_sha256"] == metadata["model_state_sha256_after"], name
        assert metadata["source_digest"] == frozen["protocol"]["source_digest"], name
        assert metadata["model_weights_sha256"] == frozen["protocol"]["weights_sha256"], name
        assert metadata["gradient_images"] == metadata["max_gradient_images"], name
        assert metadata["gradient_images"] == 4_000_000, name
        assert metadata["outer_updates"] == (4000 if method == "sga" else 16000), name
        assert metadata["backward_passes"] == (400000 if method == "sga" else 16000), name
        assert metadata["inner_updates"] == (400000 if method == "sga" else 0), name
        assert metadata["validation_overlap"] == (size == 50000), name
        assert metrics["test_is_independent_holdout"] is False, name
        train = np.load(directory / "train_indices.npy")
        validation = np.load(directory / "validation_indices.npy")
        assert len(train) == size and len(np.unique(train)) == size, name
        assert len(validation) == 5000, name
        if size < 50000:
            assert not np.intersect1d(train, validation).size, name
        for label, filename in (("fixed", "fixed_perturbation.pt"),
                                ("extended", "perturbation.pt"),
                                ("best_validation", "best_perturbation.pt")):
            delta = load_uap(directory / filename)
            assert tuple(delta.shape) == (1, 3, 32, 32), (name, filename)
            assert torch.isfinite(delta).all(), (name, filename)
            assert float(delta.abs().max()) <= config["epsilon"] + 1e-7, (name, filename)
            values = metrics[label]
            assert values["examples"] == 10000, (name, label)
            assert sum(values["perturbed_prediction_counts"]) == 10000, (name, label)
            assert abs(values["clean_accuracy"] - 0.9307) < 1e-6, (name, label)
            if label != "best_validation":
                rows.append({"run": name, "checkpoint": label,
                             "FR": values["fooling_rate"],
                             "ASR": values["attack_success_rate"]})
        checkpoint = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=True)
        assert checkpoint["protocol_hash"] == frozen["protocol_hash"], name
        torch.testing.assert_close(checkpoint["delta"], load_uap(directory / "perturbation.pt"), rtol=0, atol=0)
    summary = pd.read_csv(root / "summary.csv")
    assert len(summary) == 12, f"Expected 12 comparison rows, got {len(summary)}"
    keys = ["method", "train_size", "compute_budget"]
    expected = pd.concat(run_summaries, ignore_index=True)
    pd.testing.assert_frame_equal(
        summary.drop(columns="run_dir").sort_values(keys).reset_index(drop=True),
        expected.drop(columns="run_dir").sort_values(keys).reset_index(drop=True),
    )
    receipt = {"sha256_files_verified": len(manifest), "completed_runs_verified": 6,
               "uaps_verified": 18, "comparison_rows": len(summary), "metrics": rows}
    (root / "local_verification.json").write_text(json.dumps(receipt, indent=2))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/uap_ablation"))
    parser.add_argument("--run-name", default="gpu_20261204_budget3")
    args = parser.parse_args()
    print(json.dumps(verify(args.root, args.run_name), indent=2))
