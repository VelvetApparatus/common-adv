"""Spherical K-Means on unit vectors; no labels or dimensionality reduction."""

import numpy as np
import torch


@torch.no_grad()
def spherical_kmeans(
    directions: np.ndarray,
    *,
    k: int = 10,
    n_init: int = 5,
    max_iter: int = 100,
    tol: float = 1e-5,
    seed: int = 42,
    device: str = "cpu",
) -> dict:
    """Maximize mean assigned cosine, renormalizing centroids every iteration.

    Input rows must already be finite unit vectors. Zero vectors are rejected,
    not assigned arbitrary directions. Only N-by-k similarities are constructed.
    All initializations are returned; the winner uses only the internal objective.
    Empty/cancelling centroids restart from distinct worst-represented points.
    """
    if k < 1 or n_init < 1 or max_iter < 1 or tol < 0:
        raise ValueError("Invalid K-Means parameters")
    x = torch.as_tensor(directions, dtype=torch.float32, device=device)
    if x.ndim != 2 or x.shape[0] < k or x.shape[1] == 0:
        raise ValueError("Expected [N,d] unit vectors with N >= k and d > 0")
    if not torch.isfinite(x).all():
        raise ValueError("Directions must be finite")
    norms = x.norm(dim=1)
    if not torch.allclose(norms, torch.ones_like(norms), atol=1e-4, rtol=1e-4):
        raise ValueError("Directions must be nonzero unit vectors")

    runs = []
    assignments = []
    best_objective = -float("inf")
    best_centroids = None
    best_run = 0
    for run in range(n_init):
        generator = torch.Generator(device="cpu").manual_seed(seed + run)
        indices = torch.randperm(len(x), generator=generator)[:k].to(x.device)
        centroids = x[indices].clone()
        previous_labels = None
        converged = False
        empty_restarts = 0
        for iteration in range(1, max_iter + 1):
            similarities = x @ centroids.T  # [N,k], never [N,N].
            best_cosines, labels = similarities.max(dim=1)
            sums = torch.zeros_like(centroids)
            sums.index_add_(0, labels, x)
            lengths = sums.norm(dim=1)
            empty = lengths <= 1e-12
            empty_count = int(empty.sum().item())
            if empty_count:
                worst = best_cosines.argsort()[:empty_count]
                sums[empty] = x[worst]
                lengths = sums.norm(dim=1)
                empty_restarts += empty_count
            updated = sums / lengths[:, None]
            movement = (updated - centroids).norm(dim=1).max().item()
            unchanged = previous_labels is not None and torch.equal(labels, previous_labels)
            centroids = updated
            if empty_count == 0 and (unchanged or movement <= tol):
                converged = True
                break
            previous_labels = labels
        similarities = x @ centroids.T
        best_cosines, labels = similarities.max(dim=1)
        objective = float(best_cosines.double().mean().cpu().item()) if device != "mps" else float(best_cosines.mean().item())
        sizes = torch.bincount(labels, minlength=k).cpu().numpy()
        assignments.append(labels.cpu().numpy())
        runs.append({
            "run": run, "seed": seed + run, "objective": objective,
            "iterations": iteration, "converged": converged,
            "empty_restarts": empty_restarts, "cluster_sizes": sizes.tolist(),
        })
        if objective > best_objective:
            best_objective = objective
            best_run = run
            best_centroids = centroids.cpu().numpy().copy()
    return {
        "labels": assignments[best_run], "centroids": best_centroids,
        "objective": best_objective, "best_run": best_run,
        "run_labels": np.stack(assignments), "runs": runs,
    }
