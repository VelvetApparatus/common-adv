"""MinIO storage for model checkpoints."""

import os
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv
from minio import Minio
from minio.error import S3Error


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUCKET = "model-weights"
DEFAULT_PREFIX = "common-adv/pretrained"


def load_storage_environment() -> None:
    """Load project-level .env without overriding variables supplied by the shell."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)


def _required_env(name: str, alternative: str | None = None) -> str:
    value = os.getenv(name) or (os.getenv(alternative) if alternative else None)
    if not value:
        keys = f"{name}"
        if alternative:
            keys += f" (or {alternative})"
        raise RuntimeError(f"Missing MinIO setting {keys} in environment or project .env")
    return value


def _parse_bool(value: str, name: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be one of true/false, 1/0, yes/no, on/off")


def create_minio_client() -> Minio:
    """Build a MinIO client from MINIO_HOST and the project's key variables."""
    load_storage_environment()
    raw_host = _required_env("MINIO_HOST")
    parsed = urlsplit(raw_host if "://" in raw_host else f"//{raw_host}")
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise ValueError("MINIO_HOST must contain only a host and optional port, without a path")
    endpoint = parsed.netloc or parsed.path
    secure_setting = os.getenv("MINIO_SECURE")
    secure = (
        _parse_bool(secure_setting, "MINIO_SECURE")
        if secure_setting is not None
        else parsed.scheme == "https"
    )
    return Minio(
        endpoint=endpoint,
        access_key=_required_env("MINIO_PUBLIC_KEY", "MINIO_ACCESS_KEY"),
        secret_key=_required_env("MINIO_PRIVATE_KEY", "MINIO_SECRET_KEY"),
        secure=secure,
    )


def get_bucket_name(explicit: str | None = None) -> str:
    load_storage_environment()
    return explicit or os.getenv("MINIO_BUCKET") or DEFAULT_BUCKET


def get_object_name(local_path: Path, prefix: str | None = None) -> str:
    load_storage_environment()
    object_prefix = (prefix if prefix is not None else os.getenv("MINIO_PREFIX", DEFAULT_PREFIX)).strip("/")
    filename = local_path.name
    return f"{object_prefix}/{filename}" if object_prefix else filename


def _require_bucket(client: Minio, bucket: str) -> None:
    if not client.bucket_exists(bucket):
        raise RuntimeError(
            f"MinIO bucket {bucket!r} does not exist. Create it in MinIO or set MINIO_BUCKET."
        )


def upload_file(local_path: Path, bucket: str, object_name: str) -> None:
    local_path = local_path.expanduser()
    if not local_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {local_path}")
    client = create_minio_client()
    _require_bucket(client, bucket)
    result = client.fput_object(bucket, object_name, str(local_path))
    print(f"Uploaded {local_path} -> s3://{bucket}/{object_name} ({result.etag})")


def download_file(local_path: Path, bucket: str, object_name: str) -> None:
    local_path = local_path.expanduser()
    client = create_minio_client()
    _require_bucket(client, bucket)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{local_path.name}.", suffix=".part", dir=local_path.parent, delete=False
        ) as temp_file:
            temp_path = Path(temp_file.name)
        client.fget_object(bucket, object_name, str(temp_path))
        temp_path.replace(local_path)
    except S3Error as exc:
        if exc.code in {"NoSuchKey", "NoSuchObject", "NotFound"}:
            raise FileNotFoundError(
                f"Checkpoint s3://{bucket}/{object_name} was not found"
            ) from exc
        raise
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    print(f"Downloaded s3://{bucket}/{object_name} -> {local_path}")


def ensure_local_checkpoints(paths: list[Path]) -> None:
    """Download missing checkpoints; leave existing local files untouched."""
    missing = [path.expanduser() for path in paths if not path.expanduser().is_file()]
    if not missing:
        return
    bucket = get_bucket_name()
    for local_path in missing:
        download_file(local_path, bucket, get_object_name(local_path))
