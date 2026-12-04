"""Pytest fixtures providing a real locally fitted scikit-learn test model."""

from __future__ import annotations

from pathlib import Path
import pytest

from app.config import Settings
from training.train import train_and_save


@pytest.fixture()
def sample_dataset_csv(tmp_path: Path) -> Path:
    """Create a synthetic Bengaluru_House_Data.csv fixture including ranges and missing values."""
    csv_path = tmp_path / "Bengaluru_House_Data.csv"
    rows = [
        "area_type,availability,location,size,society,total_sqft,bath,balcony,price",
        "Super built-up Area,Ready To Move,Whitefield,2 BHK,CoA,1150,2,1,68.0",
        "Super built-up Area,Ready To Move,Whitefield,3 BHK,CoA,1450,2,2,92.0",
        "Super built-up Area,Ready To Move,Whitefield,3 BHK,CoA,1600 - 1800,3,2,112.0",
        "Super built-up Area,Ready To Move,Whitefield,4 BHK,CoA,2400,,3,168.0",
        "Plot Area,Ready To Move,Indiranagar,2 BHK,CoB,1100,2,1,115.0",
        "Super built-up Area,Ready To Move,Indiranagar,3 BHK,CoB,1550,3,2,165.0",
        "Super built-up Area,Ready To Move,Indiranagar,4 Bedroom,CoB,2200,4,2,240.0",
        "Super built-up Area,Ready To Move,Koramangala,2 BHK,CoC,1050,2,1,102.0",
        "Super built-up Area,Ready To Move,Koramangala,3 BHK,CoC,1500,3,2,148.0",
        "Super built-up Area,Ready To Move,Koramangala,3 BHK,CoC,1700,3,2,170.0",
        "Super built-up Area,Ready To Move,Electronic City,2 BHK,CoD,980,2,1,42.0",
        "Super built-up Area,Ready To Move,Electronic City,3 BHK,CoD,1350,2,2,58.0",
        # Rows with unparseable units or missing required fields should be dropped cleanly
        "Plot Area,Ready To Move,Whitefield,2 BHK,CoA,34.46Sq. Meter,2,1,50.0",
        "Plot Area,Ready To Move,,2 BHK,CoA,1200,2,1,75.0",
    ]
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return csv_path


@pytest.fixture()
def local_artifacts_dir(tmp_path: Path, sample_dataset_csv: Path) -> Path:
    """Train a real scikit-learn pipeline and save model.joblib + metadata.json locally."""
    artifacts_dir = tmp_path / "artifacts"
    train_and_save(
        dataset_path=sample_dataset_csv,
        output_dir=artifacts_dir,
        model_version="test-v1",
        test_size=0.25,
        random_state=42,
    )
    return artifacts_dir


@pytest.fixture()
def local_settings(local_artifacts_dir: Path) -> Settings:
    """Settings configured to load the real local test model without S3 access."""
    return Settings(
        model_s3_uri="s3://unused-bucket/models/bengaluru/v1/model.joblib",
        metadata_s3_uri=None,
        model_version="test-v1",
        aws_region="us-east-2",
        local_model_dir=str(local_artifacts_dir),
    )
