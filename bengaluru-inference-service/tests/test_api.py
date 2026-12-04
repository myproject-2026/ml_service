"""Tests for FastAPI endpoints, artifact compatibility, unavailability, and training CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

from fastapi.testclient import TestClient
import joblib
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from app.config import Settings, derive_sibling_metadata_uri
from app.main import create_app
from training.train import main as train_main, parse_area_sqft


def test_health_ready(local_settings: Settings) -> None:
    app = create_app(settings=local_settings)
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_version": "test-v1"}


def test_localities_returns_metadata_list(local_settings: Settings) -> None:
    app = create_app(settings=local_settings)
    with TestClient(app) as client:
        response = client.get("/localities")
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "test-v1"
    assert isinstance(body["localities"], list)
    assert len(body["localities"]) > 0
    assert "Whitefield" in body["localities"]


def test_predict_success_with_real_fitted_model(local_settings: Settings) -> None:
    app = create_app(settings=local_settings)
    with TestClient(app) as client:
        loc_resp = client.get("/localities")
        supported_locality = loc_resp.json()["localities"][0]

        payload = {
            "location": supported_locality,
            "area_sqft": 1450,
            "bhk": 3,
            "bathrooms": 2,
        }
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "test-v1"
    assert isinstance(body["price_lakh"], float)
    assert math.isfinite(body["price_lakh"])
    assert body["price_lakh"] > 0


@pytest.mark.parametrize(
    "payload",
    [
        {"location": "UnsupportedLocalityXYZ", "area_sqft": 1450, "bhk": 3, "bathrooms": 2},
        {"location": "", "area_sqft": 1450, "bhk": 3, "bathrooms": 2},
        {"location": "Whitefield", "area_sqft": 0, "bhk": 3, "bathrooms": 2},
        {"location": "Whitefield", "area_sqft": -500, "bhk": 3, "bathrooms": 2},
        {"location": "Whitefield", "area_sqft": 1450, "bhk": 0, "bathrooms": 2},
        {"location": "Whitefield", "area_sqft": 1450, "bhk": 2.5, "bathrooms": 2},
        {"location": "Whitefield", "area_sqft": 1450, "bhk": 3, "bathrooms": 0},
        {"location": "Whitefield", "area_sqft": 1450, "bhk": 3, "bathrooms": True},
        {"location": "Whitefield", "area_sqft": 1450, "bhk": 3},
    ],
)
def test_predict_rejects_invalid_inputs_and_unsupported_locality(
    local_settings: Settings, payload: dict
) -> None:
    app = create_app(settings=local_settings)
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_unavailable_model_returns_503(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    broken_settings = Settings(
        model_s3_uri="s3://unused-bucket/models/bengaluru/v1/model.joblib",
        metadata_s3_uri=None,
        model_version="v1",
        aws_region="us-east-2",
        local_model_dir=str(missing_dir),
    )
    app = create_app(settings=broken_settings)
    with TestClient(app) as client:
        health_resp = client.get("/health")
        localities_resp = client.get("/localities")
        predict_resp = client.post(
            "/predict",
            json={"location": "Whitefield", "area_sqft": 1450, "bhk": 3, "bathrooms": 2},
        )

    assert health_resp.status_code == 503
    assert localities_resp.status_code == 503
    assert predict_resp.status_code == 503


def test_compatibility_with_legacy_column_names(tmp_path: Path) -> None:
    """Verify inference works if an existing artifact uses total_sqft/bath and 'locations'."""
    df = pd.DataFrame(
        [
            {"location": "Whitefield", "total_sqft": 1200.0, "bhk": 2, "bath": 2, "price": 72.0},
            {"location": "Whitefield", "total_sqft": 1500.0, "bhk": 3, "bath": 3, "price": 98.0},
            {"location": "Indiranagar", "total_sqft": 1400.0, "bhk": 3, "bath": 2, "price": 145.0},
        ]
    )
    pipe = Pipeline(
        steps=[
            (
                "prep",
                ColumnTransformer(
                    [
                        ("loc", OneHotEncoder(handle_unknown="ignore"), ["location"]),
                        ("num", "passthrough", ["total_sqft", "bhk", "bath"]),
                    ]
                ),
            ),
            ("reg", LinearRegression()),
        ]
    )
    pipe.fit(df[["location", "total_sqft", "bhk", "bath"]], df["price"])

    legacy_dir = tmp_path / "legacy_v1"
    legacy_dir.mkdir()
    joblib.dump(pipe, legacy_dir / "model.joblib")
    (legacy_dir / "metadata.json").write_text(
        json.dumps({"locations": ["Whitefield", "Indiranagar"], "version": "v1"}),
        encoding="utf-8",
    )

    settings = Settings(
        model_s3_uri="s3://unused/models/bengaluru/v1/model.joblib",
        metadata_s3_uri=None,
        model_version="v1",
        aws_region="us-east-2",
        local_model_dir=str(legacy_dir),
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        assert client.get("/localities").json()["localities"] == [
            "Whitefield",
            "Indiranagar",
        ]
        resp = client.post(
            "/predict",
            json={"location": "Whitefield", "area_sqft": 1450, "bhk": 3, "bathrooms": 2},
        )
        assert resp.status_code == 200
        assert resp.json()["model_version"] == "v1"


def test_parse_area_sqft_ranges_and_units() -> None:
    assert parse_area_sqft("1450") == 1450.0
    assert parse_area_sqft("2100 - 2850") == 2475.0
    assert math.isnan(parse_area_sqft("34.46Sq. Meter"))
    assert math.isnan(parse_area_sqft(None))


def test_derive_sibling_metadata_uri() -> None:
    assert (
        derive_sibling_metadata_uri(
            "s3://bengaluru-house-price-models-433550146246-us-east-2-an/models/bengaluru/v1/model.joblib"
        )
        == "s3://bengaluru-house-price-models-433550146246-us-east-2-an/models/bengaluru/v1/metadata.json"
    )


def test_training_keeps_local_files_when_s3_upload_fails(
    tmp_path: Path, sample_dataset_csv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_upload(*args, **kwargs):
        raise RuntimeError("Simulated S3 network/IAM error")

    monkeypatch.setattr("training.train.upload_artifacts_to_s3", failing_upload)

    out_dir = tmp_path / "trained_out"
    exit_code = train_main(
        [
            "--dataset",
            str(sample_dataset_csv),
            "--output-dir",
            str(out_dir),
            "--output-s3",
            "s3://bengaluru-house-price-models-433550146246-us-east-2-an/models/bengaluru/module2/v1/",
        ]
    )

    assert exit_code == 1
    assert (out_dir / "model.joblib").is_file()
    assert (out_dir / "metadata.json").is_file()
