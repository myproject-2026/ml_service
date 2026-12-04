"""Standalone CLI for training and exporting the Bengaluru house price regression model.

Missing-value and area-range handling:
1. Required fields (`location`, `area_sqft`/`total_sqft`, `bhk`/`size`, `price`):
   Rows with missing, blank, unparseable, or non-positive values are dropped.
2. Area ranges (`total_sqft`):
   - Plain numbers (e.g., "1056", "1200.5") are parsed directly as floats.
   - Ranges (e.g., "2100 - 2850") are converted to their arithmetic midpoint (2475.0).
   - Non-square-foot unit strings (e.g., "34.46Sq. Meter", "4125Perch") or invalid
     tokens become NaN and are dropped.
3. Bedroom count (`size`):
   - Leading integer is extracted from strings such as "2 BHK", "4 Bedroom", or "1 RK".
4. Bathroom count (`bath` / `bathrooms`):
   - Missing or non-positive values are coerced to NaN and imputed inside the
     scikit-learn Pipeline using `SimpleImputer(strategy="median")` fitted strictly
     on the training split to prevent data leakage.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import posixpath
import re
import sys
from typing import Any
from urllib.parse import urlparse

import boto3
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

_RANGE_PATTERN = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*$")
_NUMBER_PATTERN = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*$")
_BHK_PATTERN = re.compile(r"^\s*(\d+)")


@dataclass(frozen=True)
class TrainingResult:
    """Outputs and held-out evaluation metrics from a training run."""

    model_path: Path
    metadata_path: Path
    mae_lakh: float
    rmse_lakh: float
    r2: float
    train_samples: int
    test_samples: int
    localities_count: int


def parse_area_sqft(value: Any) -> float:
    """Parse a total_sqft cell (single number or 'low - high' range) into float sqft.

    Returns math.nan for missing values or non-sqft unit strings (e.g. '34.46Sq. Meter').
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return math.nan
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        return numeric if math.isfinite(numeric) and numeric > 0 else math.nan

    text = str(value).strip()
    if not text:
        return math.nan

    range_match = _RANGE_PATTERN.match(text)
    if range_match:
        low = float(range_match.group(1))
        high = float(range_match.group(2))
        midpoint = (low + high) / 2.0
        return midpoint if midpoint > 0 else math.nan

    number_match = _NUMBER_PATTERN.match(text)
    if number_match:
        numeric = float(number_match.group(1))
        return numeric if numeric > 0 else math.nan

    return math.nan


def parse_bhk(value: Any) -> float:
    """Extract positive integer BHK count from values like '2 BHK' or '4 Bedroom'."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return math.nan
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = int(value) if float(value).is_integer() else -1
        return float(numeric) if numeric > 0 else math.nan

    text = str(value).strip()
    match = _BHK_PATTERN.match(text)
    if not match:
        return math.nan
    parsed = int(match.group(1))
    return float(parsed) if parsed > 0 else math.nan


def load_and_clean_dataset(dataset_path: Path) -> pd.DataFrame:
    """Load Bengaluru_House_Data.csv and prepare standardized modeling columns."""
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    raw_df = pd.read_csv(dataset_path)
    if raw_df.empty:
        raise ValueError(f"Dataset {dataset_path} is empty.")

    # Resolve column aliases so both raw Bengaluru_House_Data.csv and pre-renamed CSVs work
    col_map = {col.strip().lower(): col for col in raw_df.columns}

    loc_col = col_map.get("location")
    area_col = col_map.get("total_sqft") or col_map.get("area_sqft")
    bhk_col = col_map.get("size") or col_map.get("bhk")
    bath_col = col_map.get("bath") or col_map.get("bathrooms")
    price_col = col_map.get("price") or col_map.get("price_lakh")

    missing_cols = [
        name
        for name, col in [
            ("location", loc_col),
            ("total_sqft/area_sqft", area_col),
            ("size/bhk", bhk_col),
            ("bath/bathrooms", bath_col),
            ("price/price_lakh", price_col),
        ]
        if col is None
    ]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required columns: {', '.join(missing_cols)}"
        )

    cleaned = pd.DataFrame(
        {
            "location": raw_df[loc_col].astype("string").str.strip(),
            "area_sqft": raw_df[area_col].map(parse_area_sqft),
            "bhk": raw_df[bhk_col].map(parse_bhk),
            "bathrooms": pd.to_numeric(raw_df[bath_col], errors="coerce"),
            "price_lakh": pd.to_numeric(raw_df[price_col], errors="coerce"),
        }
    )

    # Treat non-positive bathroom counts as missing so the training-split imputer handles them
    cleaned.loc[cleaned["bathrooms"] <= 0, "bathrooms"] = np.nan

    # Drop rows missing required target or core non-imputable features
    cleaned = cleaned.dropna(subset=["location", "area_sqft", "bhk", "price_lakh"])
    cleaned = cleaned[
        (cleaned["location"] != "")
        & (cleaned["area_sqft"] > 0)
        & (cleaned["bhk"] > 0)
        & (cleaned["price_lakh"] > 0)
    ].copy()

    cleaned["location"] = cleaned["location"].astype(str)
    cleaned["bhk"] = cleaned["bhk"].astype(int)
    cleaned["price_lakh"] = cleaned["price_lakh"].astype(float)

    if len(cleaned) < 5:
        raise ValueError(
            f"Not enough valid rows after cleaning ({len(cleaned)} rows remaining)."
        )

    return cleaned.reset_index(drop=True)


def build_pipeline() -> Pipeline:
    """Build a lightweight CPU-friendly scikit-learn regression pipeline."""
    numeric_features = ["area_sqft", "bhk", "bathrooms"]
    categorical_features = ["location"]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", Ridge(alpha=1.0)),
        ]
    )


def parse_s3_prefix(s3_prefix_uri: str) -> tuple[str, str]:
    """Parse s3://bucket/prefix/ into (bucket, normalized_prefix)."""
    parsed = urlparse(s3_prefix_uri.strip())
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(
            f"Invalid --output-s3 URI: {s3_prefix_uri!r}. Expected s3://<bucket>/<prefix>/"
        )
    prefix = parsed.path.strip("/")
    return parsed.netloc, prefix


def upload_artifacts_to_s3(
    model_path: Path,
    metadata_path: Path,
    output_s3_prefix: str,
    aws_region: str,
) -> tuple[str, str]:
    """Upload model.joblib and metadata.json to known S3 object keys."""
    bucket, prefix = parse_s3_prefix(output_s3_prefix)
    model_key = posixpath.join(prefix, "model.joblib") if prefix else "model.joblib"
    metadata_key = (
        posixpath.join(prefix, "metadata.json") if prefix else "metadata.json"
    )

    s3_client = boto3.client("s3", region_name=aws_region)
    s3_client.upload_file(str(model_path), bucket, model_key)
    s3_client.upload_file(str(metadata_path), bucket, metadata_key)

    return f"s3://{bucket}/{model_key}", f"s3://{bucket}/{metadata_key}"


def train_and_save(
    dataset_path: Path,
    output_dir: Path,
    model_version: str = "v1",
    test_size: float = 0.2,
    random_state: int = 42,
    min_location_count: int = 1,
) -> TrainingResult:
    """Train the regression pipeline on the training split and save artifacts locally."""
    df = load_and_clean_dataset(dataset_path)

    feature_columns = ["location", "area_sqft", "bhk", "bathrooms"]
    X = df[feature_columns].copy()
    y = df["price_lakh"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Optional rare-locality grouping computed strictly on the training split
    if min_location_count > 1:
        counts = X_train["location"].value_counts()
        keep_locations = set(counts[counts >= min_location_count].index)
        X_train["location"] = X_train["location"].where(
            X_train["location"].isin(keep_locations), "other"
        )
        X_test["location"] = X_test["location"].where(
            X_test["location"].isin(keep_locations), "other"
        )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    mae_lakh = float(mean_absolute_error(y_test, y_pred))
    rmse_lakh = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    encoder: OneHotEncoder = pipeline.named_steps["preprocessor"].named_transformers_[
        "cat"
    ]
    learned_localities = sorted(str(loc) for loc in encoder.categories_[0])

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    metadata_path = output_dir / "metadata.json"

    joblib.dump(pipeline, model_path, compress=3)

    metadata = {
        "model_version": model_version,
        "localities": learned_localities,
        "feature_columns": feature_columns,
        "target_unit": "INR_lakh",
        "model_type": "RidgeRegressionPipeline",
        "metrics": {
            "mae_lakh": round(mae_lakh, 4),
            "rmse_lakh": round(rmse_lakh, 4),
            "r2": round(r2, 4),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
        },
        "preprocessing": {
            "missing_values": (
                "Dropped rows missing location, area_sqft, bhk, or price; "
                "imputed missing bathrooms using training-split median."
            ),
            "area_ranges": (
                "Parsed 'low - high' sqft ranges to their midpoint; "
                "dropped non-sqft unit strings."
            ),
            "min_location_count": min_location_count,
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    with metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return TrainingResult(
        model_path=model_path,
        metadata_path=metadata_path,
        mae_lakh=mae_lakh,
        rmse_lakh=rmse_lakh,
        r2=r2,
        train_samples=int(len(X_train)),
        test_samples=int(len(X_test)),
        localities_count=len(learned_localities),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Bengaluru house price regression pipeline and optionally upload to S3."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
        help="Path to Bengaluru_House_Data.csv",
    )
    parser.add_argument(
        "--output-s3",
        required=False,
        default=None,
        help=(
            "Optional S3 prefix URI to upload model.joblib and metadata.json "
            "(e.g., s3://bengaluru-house-price-models-433550146246-us-east-2-an/models/bengaluru/module2/v1/)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        required=False,
        type=Path,
        default=Path("artifacts"),
        help="Local directory to write model.joblib and metadata.json (default: ./artifacts).",
    )
    parser.add_argument(
        "--model-version",
        required=False,
        default="v1",
        help="Model version string stored in metadata.json (default: v1).",
    )
    parser.add_argument(
        "--aws-region",
        required=False,
        default=os.getenv("AWS_REGION", "us-east-2"),
        help="AWS region for S3 upload (default: AWS_REGION env var or us-east-2).",
    )
    parser.add_argument(
        "--test-size",
        required=False,
        type=float,
        default=0.2,
        help="Held-out test split fraction (default: 0.2).",
    )
    parser.add_argument(
        "--random-state",
        required=False,
        type=int,
        default=42,
        help="Random seed for train/test split (default: 42).",
    )
    parser.add_argument(
        "--min-location-count",
        required=False,
        type=int,
        default=1,
        help="Group training-split localities with fewer rows into 'other' (default: 1, no grouping).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    result = train_and_save(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        model_version=args.model_version,
        test_size=args.test_size,
        random_state=args.random_state,
        min_location_count=args.min_location_count,
    )

    print(
        f"Training complete: train={result.train_samples}, test={result.test_samples}, "
        f"localities={result.localities_count}"
    )
    print(
        f"Held-out evaluation: MAE={result.mae_lakh:.4f} INR lakh, "
        f"RMSE={result.rmse_lakh:.4f} INR lakh, R2={result.r2:.4f}"
    )
    print(f"Saved model locally:    {result.model_path}")
    print(f"Saved metadata locally: {result.metadata_path}")

    if args.output_s3:
        try:
            model_uri, metadata_uri = upload_artifacts_to_s3(
                model_path=result.model_path,
                metadata_path=result.metadata_path,
                output_s3_prefix=args.output_s3,
                aws_region=args.aws_region,
            )
            print(f"Uploaded model to S3:    {model_uri}")
            print(f"Uploaded metadata to S3: {metadata_uri}")
        except Exception as exc:
            print(
                f"ERROR: S3 upload failed ({exc}). Local artifacts were preserved at "
                f"{result.model_path} and {result.metadata_path}.",
                file=sys.stderr,
            )
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
