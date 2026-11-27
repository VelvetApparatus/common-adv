from collections import OrderedDict
from pathlib import Path

import torch


def _extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "net", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                checkpoint = value
                break

    if not isinstance(checkpoint, dict) or not checkpoint:
        raise ValueError("Checkpoint does not contain a non-empty state_dict")

    state_dict = OrderedDict(checkpoint)
    for prefix in ("module.", "_orig_mod.", "model."):
        if all(key.startswith(prefix) for key in state_dict):
            state_dict = OrderedDict(
                (key[len(prefix):], value) for key, value in state_dict.items()
            )
    return state_dict


def load_checkpoint(model, weights_path: str, device: str = "cpu"):
    if not weights_path:
        raise ValueError("weights_path must be set when pretrained=True")

    path = Path(weights_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")

    # Load on CPU first, then let get_model move the finished model to its device.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state_dict = _extract_state_dict(checkpoint)
    model.load_state_dict(state_dict, strict=True)
    return model
