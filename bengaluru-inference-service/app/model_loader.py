"""Model and metadata loading from S3 (IAM role) or trusted local artifacts."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import tempfile
from typing import Any

import boto3
import joblib
import numpy as np
import pandas as pd

from app.config import Settings, derive_sibling_metadata_uri, parse_s3_uri

_NUMERIC_DATA_COLUMN_NAMES = {
    "total_sqft",
    "area_sqft",
    "sqft",
    "area",
    "bath",
    "bathrooms",
    "baths",
    "bhk",
    "bedrooms",
    "size",
    "price",
    "price_lakh",
}


@dataclass
class ArtifactBundle:
    """In-memory representation of the loaded model and sibling metadata."""

    model: Any
    metadata: dict[str, Any]
    localities: list[str]
    model_version: str
    feature_columns: list[str] | None = None
    data_columns: list[str] | None = None
    _exact_localities: set[str] = field(init=False, repr=False)
    _lower_localities: dict[str, str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._exact_localities = set(self.localities)
        self._lower_localities = {loc.lower(): loc for loc in self.localities}

    def resolve_location(self, raw_location: str) -> str | None:
        """Return the canonical supported locality name, or None if unsupported."""
        cleaned = raw_location.strip()
        if cleaned in self._exact_localities:
            return cleaned
        return self._lower_localities.get(cleaned.lower())


def _unwrap_model(loaded_obj: Any) -> Any:
    """Extract an estimator/pipeline with .predict() from a joblib artifact."""
    if hasattr(loaded_obj, "predict"):
        return loaded_obj

    if isinstance(loaded_obj, dict):
        for candidate_key in ("pipeline", "model", "estimator"):
            candidate = loaded_obj.get(candidate_key)
            if candidate is not None and hasattr(candidate, "predict"):
                return candidate

    raise ValueError(
        "Loaded model.joblib does not expose a .predict() method or contain a "
        "known 'pipeline'/'model'/'estimator' key."
    )


def _extract_localities(metadata: dict[str, Any]) -> list[str]:
    """Extract supported localities from metadata.json."""
    for key in ("localities", "locations", "supported_localities"):
        raw = metadata.get(key)
        if isinstance(raw, list):
            cleaned = [str(item).strip() for item in raw if str(item).strip()]
            # Preserve unique values while keeping deterministic ordering
            unique_locs = list(dict.fromkeys(cleaned))
            if unique_locs:
                return unique_locs

    # Fallback for legacy data_columns schema (e.g., ["total_sqft", "bath", "bhk", "whitefield", ...])
    data_columns = metadata.get("data_columns")
    if isinstance(data_columns, list):
        extracted: list[str] = []
        for col in data_columns:
            col_str = str(col).strip()
            if not col_str or col_str.lower() in _NUMERIC_DATA_COLUMN_NAMES:
                continue
            if col_str.lower().startswith("location_"):
                col_str = col_str[len("location_") :]
            if col_str:
                extracted.append(col_str)
        unique_locs = list(dict.fromkeys(extracted))
        if unique_locs:
            return unique_locs

    raise ValueError(
        "metadata.json does not contain a non-empty 'localities' (or compatible) list."
    )


def _extract_feature_columns(model: Any, metadata: dict[str, Any]) -> list[str] | None:
    """Determine expected input feature column names for DataFrame-based pipelines."""
    for key in ("feature_columns", "features", "input_columns"):
        raw = metadata.get(key)
        if isinstance(raw, list) and raw:
            return [str(col) for col in raw]

    feature_names_in = getattr(model, "feature_names_in_", None)
    if feature_names_in is not None and len(feature_names_in) > 0:
        return [str(col) for col in feature_names_in]

    return None


def _build_bundle_from_files(
    model_path: Path, metadata_path: Path, configured_version: str
) -> ArtifactBundle:
    """Load model.joblib and metadata.json from trusted local paths."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Model artifact not found at {model_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found at {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    if not isinstance(metadata, dict):
        raise ValueError("metadata.json must contain a JSON object.")

    raw_model = joblib.load(model_path)
    model = _unwrap_model(raw_model)
    localities = _extract_localities(metadata)
    feature_columns = _extract_feature_columns(model, metadata)

    raw_data_columns = metadata.get("data_columns")
    data_columns = (
        [str(col) for col in raw_data_columns]
        if isinstance(raw_data_columns, list) and raw_data_columns
        else None
    )

    version = (
        configured_version
        or str(metadata.get("model_version") or metadata.get("version") or "v1").strip()
    )

    return ArtifactBundle(
        model=model,
        metadata=metadata,
        localities=localities,
        model_version=version,
        feature_columns=feature_columns,
        data_columns=data_columns,
    )


def load_artifact_bundle(settings: Settings) -> ArtifactBundle:
    """Load model.joblib and metadata.json from LOCAL_MODEL_DIR or S3."""
    if settings.local_model_dir:
        base_dir = Path(settings.local_model_dir).resolve()
        model_path = (base_dir / "model.joblib").resolve()
        metadata_path = (base_dir / "metadata.json").resolve()
        if not model_path.is_relative_to(base_dir) or not metadata_path.is_relative_to(
            base_dir
        ):
            raise ValueError("Invalid LOCAL_MODEL_DIR artifact path.")
        return _build_bundle_from_files(
            model_path=model_path,
            metadata_path=metadata_path,
            configured_version=settings.model_version,
        )

    model_bucket, model_key = parse_s3_uri(settings.model_s3_uri)
    metadata_s3_uri = settings.metadata_s3_uri or derive_sibling_metadata_uri(
        settings.model_s3_uri
    )
    meta_bucket, meta_key = parse_s3_uri(metadata_s3_uri)

    # Uses default boto3 credential chain (EC2 IAM role house-price-predictor-ec2);
    # accesses exact known object keys only without listing the bucket.
    s3_client = boto3.client("s3", region_name=settings.aws_region)

    with tempfile.TemporaryDirectory(prefix="bengaluru_model_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        local_model_path = tmp_path / "model.joblib"
        local_metadata_path = tmp_path / "metadata.json"

        s3_client.download_file(model_bucket, model_key, str(local_model_path))
        s3_client.download_file(meta_bucket, meta_key, str(local_metadata_path))

        return _build_bundle_from_files(
            model_path=local_model_path,
            metadata_path=local_metadata_path,
            configured_version=settings.model_version,
        )


def _map_feature_value(
    column_name: str,
    location: str,
    area_sqft: float,
    bhk: int,
    bathrooms: int,
) -> Any:
    """Map an API request field to the fitted model's expected column name."""
    norm = column_name.strip().lower()
    if norm in {"location", "locality", "loc"}:
        return location
    if norm in {"area_sqft", "total_sqft", "sqft", "area"}:
        return float(area_sqft)
    if norm in {"bhk", "bedrooms", "size"}:
        return int(bhk)
    if norm in {"bathrooms", "bath", "baths"}:
        return int(bathrooms)
    raise ValueError(f"Unsupported model input feature column: {column_name!r}")


def prepare_model_inputs(
    bundle: ArtifactBundle,
    location: str,
    area_sqft: float,
    bhk: int,
    bathrooms: int,
) -> pd.DataFrame | np.ndarray:
    """Build the input payload expected by the loaded model's .predict()."""
    if bundle.feature_columns:
        row = {
            col: _map_feature_value(col, location, area_sqft, bhk, bathrooms)
            for col in bundle.feature_columns
        }
        return pd.DataFrame([row])

    if bundle.data_columns:
        vector = np.zeros((1, len(bundle.data_columns)), dtype=float)
        loc_lower = location.strip().lower()
        for idx, col in enumerate(bundle.data_columns):
            norm = col.strip().lower()
            if norm in {"area_sqft", "total_sqft", "sqft", "area"}:
                vector[0, idx] = float(area_sqft)
            elif norm in {"bhk", "bedrooms", "size"}:
                vector[0, idx] = float(bhk)
            elif norm in {"bathrooms", "bath", "baths"}:
                vector[0, idx] = float(bathrooms)
            elif norm == loc_lower or norm == f"location_{loc_lower}":
                vector[0, idx] = 1.0
        return vector

    return pd.DataFrame(
        [
            {
                "location": location,
                "area_sqft": float(area_sqft),
                "bhk": int(bhk),
                "bathrooms": int(bathrooms),
            }
        ]
    )


def predict_price_lakh(
    bundle: ArtifactBundle,
    location: str,
    area_sqft: float,
    bhk: int,
    bathrooms: int,
) -> float:
    """Run inference using the in-memory fitted model and return price in INR lakh."""
    model_inputs = prepare_model_inputs(
        bundle=bundle,
        location=location,
        area_sqft=area_sqft,
        bhk=bhk,
        bathrooms=bathrooms,
    )
    raw_pred = bundle.model.predict(model_inputs)
    price_lakh = float(np.asarray(raw_pred).ravel()[0])
    if not math.isfinite(price_lakh):
        raise ValueError("Model returned a non-finite prediction.")
    return price_lakh
