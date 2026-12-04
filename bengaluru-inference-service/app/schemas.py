"""Pydantic request and response schemas for the inference API."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    """Input payload for POST /predict."""

    location: str = Field(..., description="Supported Bengaluru locality name.")
    area_sqft: float = Field(..., description="Total built-up/carpet area in square feet.")
    bhk: int = Field(..., description="Number of bedrooms (positive integer).")
    bathrooms: int = Field(..., description="Number of bathrooms (positive integer).")

    @field_validator("location", mode="before")
    @classmethod
    def validate_location(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("location must be a string.")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("location must not be blank.")
        return cleaned

    @field_validator("area_sqft", mode="before")
    @classmethod
    def validate_area_sqft(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("area_sqft must be a positive number.")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric <= 0:
            raise ValueError("area_sqft must be a finite positive number.")
        return numeric

    @field_validator("bhk", mode="before")
    @classmethod
    def validate_bhk(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("bhk must be a positive integer.")
        if value <= 0:
            raise ValueError("bhk must be greater than 0.")
        return value

    @field_validator("bathrooms", mode="before")
    @classmethod
    def validate_bathrooms(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("bathrooms must be a positive integer.")
        if value <= 0:
            raise ValueError("bathrooms must be greater than 0.")
        return value


class PredictResponse(BaseModel):
    """Response payload for POST /predict."""

    price_lakh: float
    model_version: str


class LocalitiesResponse(BaseModel):
    """Response payload for GET /localities."""

    localities: list[str]
    model_version: str


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str
    model_version: str
