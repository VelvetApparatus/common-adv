"""Upload or download pretrained model checkpoints to/from MinIO."""

import argparse
from pathlib import Path

import yaml

from src.storage.minio import (
    DEFAULT_BUCKET,
    PROJECT_ROOT,
    download_file,
    get_bucket_name,
    get_object_name,
    load_storage_environment,
    upload_file,
)


DEFAULT_CONFIG = PROJECT_ROOT / "configs/experiments/common.yaml"


def load_model_paths(config_path: Path) -> dict[str, Path]:
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    models = config.get("models", {})
    paths = {
        name: Path(model_config["weights_path"])
        for name, model_config in models.items()
        if model_config.get("pretrained") and model_config.get("weights_path")
    }
    if not paths:
        raise ValueError(f"No pretrained model paths found in {config_path}")
    return paths


def main() -> None:
    load_storage_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("upload", "download"))
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        help="Model key from common.yaml; repeat to select multiple. Default: all models.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--bucket", default=None, help=f"Bucket (default: MINIO_BUCKET or {DEFAULT_BUCKET})")
    parser.add_argument("--prefix", default=None, help="Object prefix (default: MINIO_PREFIX or common-adv/pretrained)")
    args = parser.parse_args()

    model_paths = load_model_paths(args.config)
    selected = args.models or list(model_paths)
    unknown = sorted(set(selected) - set(model_paths))
    if unknown:
        raise SystemExit(f"Unknown model(s): {', '.join(unknown)}. Available: {', '.join(model_paths)}")

    bucket = get_bucket_name(args.bucket)
    for name in selected:
        local_path = model_paths[name]
        object_name = get_object_name(local_path, args.prefix)
        if args.action == "upload":
            upload_file(local_path, bucket, object_name)
        else:
            download_file(local_path, bucket, object_name)


if __name__ == "__main__":
    main()
