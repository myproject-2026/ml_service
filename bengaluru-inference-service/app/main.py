"""FastAPI inference API for Bengaluru house price prediction."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.model_loader import ArtifactBundle, load_artifact_bundle, predict_price_lakh
from app.schemas import (
    HealthResponse,
    LocalitiesResponse,
    PredictRequest,
    PredictResponse,
)

logger = logging.getLogger("bengaluru_inference_service")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)


def create_app(
    settings: Settings | None = None,
    preloaded_bundle: ArtifactBundle | None = None,
    disable_startup_load: bool = False,
) -> FastAPI:
    """Create and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        if preloaded_bundle is not None:
            fastapi_app.state.model_bundle = preloaded_bundle
            fastapi_app.state.load_error = None
        elif disable_startup_load:
            fastapi_app.state.model_bundle = None
            fastapi_app.state.load_error = "Model loading disabled."
        else:
            runtime_settings = settings or get_settings()
            try:
                bundle = load_artifact_bundle(runtime_settings)
                fastapi_app.state.model_bundle = bundle
                fastapi_app.state.load_error = None
                logger.info(
                    "Loaded model version=%s with %d localities.",
                    bundle.model_version,
                    len(bundle.localities),
                )
            except Exception as exc:
                fastapi_app.state.model_bundle = None
                fastapi_app.state.load_error = str(exc)
                logger.exception("Failed to load model artifacts at startup: %s", exc)

        yield

    fastapi_app = FastAPI(
        title="Bengaluru House Price Inference Service",
        version="1.0.0",
        lifespan=lifespan,
    )
    fastapi_app.state.model_bundle = preloaded_bundle
    fastapi_app.state.load_error = None

    @fastapi_app.get("/health", response_model=HealthResponse)
    def health(request: Request):
        bundle: ArtifactBundle | None = getattr(request.app.state, "model_bundle", None)
        if bundle is None:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unavailable",
                    "detail": "Model and metadata are not ready.",
                },
            )
        return HealthResponse(status="ok", model_version=bundle.model_version)

    @fastapi_app.get("/localities", response_model=LocalitiesResponse)
    def get_localities(request: Request) -> LocalitiesResponse:
        bundle: ArtifactBundle | None = getattr(request.app.state, "model_bundle", None)
        if bundle is None:
            raise HTTPException(
                status_code=503,
                detail="Model metadata is unavailable.",
            )
        return LocalitiesResponse(
            localities=bundle.localities,
            model_version=bundle.model_version,
        )

    @fastapi_app.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        bundle: ArtifactBundle | None = getattr(request.app.state, "model_bundle", None)
        if bundle is None:
            raise HTTPException(
                status_code=503,
                detail="Model is unavailable for predictions.",
            )

        canonical_location = bundle.resolve_location(payload.location)
        if canonical_location is None:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported locality: '{payload.location}'.",
            )

        try:
            estimated_price = predict_price_lakh(
                bundle=bundle,
                location=canonical_location,
                area_sqft=payload.area_sqft,
                bhk=payload.bhk,
                bathrooms=payload.bathrooms,
            )
        except Exception as exc:
            logger.exception("Prediction failed: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="Prediction failed due to an internal model error.",
            ) from exc

        return PredictResponse(
            price_lakh=round(estimated_price, 2),
            model_version=bundle.model_version,
        )

    return fastapi_app


app = create_app()
