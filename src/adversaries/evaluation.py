"""Untargeted UAP metrics with distinct FR and clean-correct ASR."""

import torch
import torch.nn.functional as F


def prediction_metrics(clean, perturbed, labels, *, class_count=10):
    clean, perturbed, labels = (torch.as_tensor(x).long().cpu() for x in (clean, perturbed, labels))
    if labels.ndim != 1 or clean.shape != labels.shape or perturbed.shape != labels.shape or not len(labels):
        raise ValueError("Expected nonempty matching prediction/label vectors")
    correct = clean.eq(labels)
    success = correct & perturbed.ne(labels)
    changed = perturbed.ne(clean)
    metrics = {
        "examples": len(labels), "clean_accuracy": float(correct.float().mean()),
        "adversarial_accuracy": float(perturbed.eq(labels).float().mean()),
        "fooling_rate": float(changed.float().mean()),
        "attack_success_rate": float(success.sum() / correct.sum()) if correct.any() else None,
        "eligible_examples": int(correct.sum()), "successful_examples": int(success.sum()),
        "perturbed_prediction_counts": torch.bincount(perturbed, minlength=class_count).tolist(),
    }
    rows = []
    for class_id in range(class_count):
        mask = labels == class_id
        eligible = mask & correct
        rows.append({
            "class_id": class_id, "examples": int(mask.sum()), "eligible": int(eligible.sum()),
            "successful": int((success & mask).sum()),
            "ASR": float((success & mask).sum() / eligible.sum()) if eligible.any() else None,
            "FR": float(changed[mask].float().mean()) if mask.any() else None,
        })
    return metrics, rows


@torch.inference_mode()
def evaluate_uap(model, loader, delta, device, *, beta=9.0, class_count=10):
    model.eval()
    clean, perturbed, labels = [], [], []
    loss_sum = 0.0
    count = 0
    for images, target in loader:
        images = images.to(device)
        before = model(images)
        pseudo = before.argmax(1)
        after = model((images + delta).clamp(0, 1))
        loss_sum += float(F.cross_entropy(after, pseudo, reduction="none").clamp(max=beta).sum())
        count += len(target)
        clean.append(pseudo.cpu())
        perturbed.append(after.argmax(1).cpu())
        labels.append(target.cpu())
    if not count:
        raise ValueError("Empty evaluation loader")
    metrics, classes = prediction_metrics(torch.cat(clean), torch.cat(perturbed), torch.cat(labels), class_count=class_count)
    metrics["clipped_pseudo_ce"] = loss_sum / count
    return metrics, classes


def perturbation_norms(delta):
    flat = delta.detach().cpu().double().flatten()
    return {"l1": float(flat.norm(1)), "l2": float(flat.norm()),
            "linf": float(flat.abs().max()), "rms": float(flat.square().mean().sqrt())}
