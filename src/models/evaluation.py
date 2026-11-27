import torch


@torch.inference_mode()
def evaluate_clean_accuracy(model, dataloader, device):
    """Return overall and per-class clean accuracy for (images, labels) batches."""
    model.eval()
    correct_by_class = None
    count_by_class = None
    total_correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)
        predictions = model(images).argmax(dim=1)
        matches = predictions.eq(labels)

        total_correct += int(matches.sum().item())
        total += labels.numel()

        n_classes = int(labels.max().item()) + 1
        if correct_by_class is None:
            correct_by_class = torch.zeros(n_classes, dtype=torch.long)
            count_by_class = torch.zeros(n_classes, dtype=torch.long)
        elif n_classes > correct_by_class.numel():
            extra = n_classes - correct_by_class.numel()
            correct_by_class = torch.cat((correct_by_class, torch.zeros(extra, dtype=torch.long)))
            count_by_class = torch.cat((count_by_class, torch.zeros(extra, dtype=torch.long)))

        correct_by_class += torch.bincount(
            labels[matches].cpu(), minlength=correct_by_class.numel()
        )
        count_by_class += torch.bincount(
            labels.cpu(), minlength=count_by_class.numel()
        )

    if total == 0:
        raise ValueError("Cannot evaluate an empty dataloader")

    per_class = {}
    for class_id in range(correct_by_class.numel()):
        class_correct = int(correct_by_class[class_id])
        class_total = int(count_by_class[class_id])
        per_class[class_id] = {
            "correct": class_correct,
            "total": class_total,
            "accuracy": class_correct / class_total if class_total else None,
        }
    return {
        "correct": total_correct,
        "total": total,
        "accuracy": total_correct / total,
        "per_class": per_class,
    }
