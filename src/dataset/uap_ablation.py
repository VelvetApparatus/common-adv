"""Fixed stratified nested CIFAR-10 indices and pilot reconstruction."""

from pathlib import Path
import json

import numpy as np
import torch


def prepare_indices(labels, directory, *, seed=42, validation_per_class=500):
    labels = np.asarray(labels, dtype=np.int64)
    if len(labels) != 50000 or not np.array_equal(np.bincount(labels), np.full(10, 5000)):
        raise ValueError("Expected the complete balanced CIFAR-10 train split")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    validation, pools = [], []
    for class_id in range(10):
        indices = rng.permutation(np.flatnonzero(labels == class_id))
        validation.extend(indices[:validation_per_class])
        pools.append(indices[validation_per_class:])
    arrays = {"validation": np.sort(validation)}
    for size in (5000, 10000, 25000):
        arrays[f"train_{size}"] = np.sort(np.concatenate([pool[:size // 10] for pool in pools]))
    arrays["train_50000"] = np.arange(50000)
    for size in (5000, 10000, 25000):
        assert not np.intersect1d(arrays[f"train_{size}"], arrays["validation"]).size
        assert np.array_equal(np.bincount(labels[arrays[f"train_{size}"]]), np.full(10, size // 10))
    for small, big in ((5000, 10000), (10000, 25000), (25000, 50000)):
        assert np.isin(arrays[f"train_{small}"], arrays[f"train_{big}"]).all()
    # Historical code: random 90/10 split, then another seeded random subset.
    split = torch.randperm(50000, generator=torch.Generator().manual_seed(seed))[:45000]
    subset = torch.randperm(45000, generator=torch.Generator().manual_seed(seed))[:5000]
    arrays["pilot_5k_reconstructed"] = split[subset].numpy()
    for name, array in arrays.items():
        path = directory / f"{name}.npy"
        if path.exists():
            np.testing.assert_array_equal(np.load(path), array, err_msg=f"Existing index manifest differs: {path}")
        else:
            np.save(path, array)
    metadata = {
        "seed": seed, "validation_size": len(arrays["validation"]),
        "pilot_reconstruction": "From recorded config under current torch; historical IDs were not saved, so exact historical identity is unverified",
        "pilot_class_counts": np.bincount(labels[arrays["pilot_5k_reconstructed"]]).tolist(),
        "pilot_overlap_new_5k": int(np.intersect1d(arrays["pilot_5k_reconstructed"], arrays["train_5000"]).size),
        "new_5k_differs": "Balanced 500/class instead of the pilot's unstratified random subset",
        "full_train_validation_overlap": True,
        "full_train_selection": "Final predeclared-budget checkpoint; overlapping monitor is never used for selection",
    }
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return arrays
