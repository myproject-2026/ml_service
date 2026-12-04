"""Runtime configuration and S3 URI helpers for bengaluru-inference-service."""

from __future__ import annotations

from dataclasses import dataclass
import os
import posixpath
from urllib.parse import urlparse

from dotenv import load_dotenv

DEFAULT_MODEL_S3_URI = (
    "s3://bengaluru-house-price-models-433550146246-us-east-2-an"
    "/models/bengaluru/v1/model.joblib"
)
DEFAULT_MODEL_VERSION = "v1"
DEFAULT_AWS_REGION = "us-east-2"


@dataclass(frozen=True)
class Settings:
    """Service configuration loaded from environment variables."""

    model_s3_uri: str
    metadata_s3_uri: str | None
    model_version: str
    aws_region: str
    local_model_dir: str | None
    host: str = "0.0.0.0"
    port: int = 8001


def get_settings() -> Settings:
    """Read configuration from environment variables (loading .env if present)."""
    load_dotenv(override=False)

    model_s3_uri = os.getenv("MODEL_S3_URI", DEFAULT_MODEL_S3_URI).strip()
    metadata_s3_uri = os.getenv("METADATA_S3_URI", "").strip() or None
    model_version = os.getenv("MODEL_VERSION", DEFAULT_MODEL_VERSION).strip()
    aws_region = (
        os.getenv("AWS_REGION", "").strip()
        or os.getenv("AWS_DEFAULT_REGION", "").strip()
        or DEFAULT_AWS_REGION
    )
    local_model_dir = os.getenv("LOCAL_MODEL_DIR", "").strip() or None
    host = os.getenv("HOST", "0.0.0.0").strip() or "0.0.0.0"
    port_raw = os.getenv("PORT", "8001").strip() or "8001"

    return Settings(
        model_s3_uri=model_s3_uri,
        metadata_s3_uri=metadata_s3_uri,
        model_version=model_version,
        aws_region=aws_region,
        local_model_dir=local_model_dir,
        host=host,
        port=int(port_raw),
    )


def parse_s3_uri(s3_uri: str) -> tuple[str, str]:
    """Parse an s3://bucket/key URI into (bucket, key)."""
    parsed = urlparse(s3_uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {s3_uri!r}. Expected s3://<bucket>/<key>.")

    key = parsed.path.lstrip("/")
    if not key:
        raise ValueError(f"Invalid S3 URI: {s3_uri!r}. Object key cannot be empty.")

    return parsed.netloc, key


def derive_sibling_metadata_uri(model_s3_uri: str) -> str:
    """Return the sibling metadata.json S3 URI in the same prefix as model_s3_uri."""
    bucket, model_key = parse_s3_uri(model_s3_uri)
    prefix = posixpath.dirname(model_key)
    metadata_key = posixpath.join(prefix, "metadata.json") if prefix else "metadata.json"
    return f"s3://{bucket}/{metadata_key}"
