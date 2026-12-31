"""
FastAPI Serving Layer for US Housing Price MLOps System.

Endpoints:
- GET  /health   : Liveness & readiness check (model + encoders loaded).
- POST /predict  : Fast price prediction using LightGBM champion.
- POST /explain  : Price prediction + SHAP drivers + Groq AI investment advice.
"""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query

from src.api.schemas import (
    ExplainResponse,
    HealthResponse,
    HouseFeaturesRequest,
    PredictionResponse,
)
from src.api.llm_agent import generate_real_estate_advice
from src.inference_pipeline.predict import load_artifacts, predict_price
from src.inference_pipeline.explain import explain_prediction, get_explainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Preload model, encoders, and SHAP explainer on server startup."""
    logger.info("Starting FastAPI server: preloading ML artifacts...")
    load_artifacts()
    get_explainer()
    logger.info("All ML artifacts loaded and ready.")
    yield


app = FastAPI(
    title="US Housing Price MLOps API",
    description="Real estate valuation API powered by LightGBM, SHAP, and Groq LLM.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Verify API and ML model readiness."""
    try:
        model, _, _ = load_artifacts()
        return HealthResponse(status="ok", model_loaded=model is not None)
    except Exception as exc:
        logger.error(f"Health check failed: {exc}")
        raise HTTPException(status_code=503, detail="Model artifacts unavailable")


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_endpoint(payload: HouseFeaturesRequest) -> PredictionResponse:
    """Return predicted housing price for given market and neighborhood features."""
    try:
        preds, _ = predict_price(payload.model_dump())
        return PredictionResponse(
            predicted_price=round(float(preds[0]), 2),
            city_full=payload.city_full,
            zipcode=payload.zipcode,
        )
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}")


@app.post("/explain", response_model=ExplainResponse, tags=["Explainability & GenAI"])
def explain_endpoint(
    payload: HouseFeaturesRequest,
    language: str = Query(default="en", pattern="^(en|uk)$", description="Language for AI advice ('en' or 'uk')"),
) -> ExplainResponse:
    """Return predicted price, top-5 SHAP drivers, and Groq AI investment summary."""
    try:
        exp = explain_prediction(payload.model_dump(), top_k=5)
        advice = generate_real_estate_advice(
            city=payload.city_full,
            zipcode=payload.zipcode,
            explanation=exp,
            language=language,
        )
        return ExplainResponse(
            predicted_price=round(exp["predicted_price"], 2),
            base_value=round(exp["base_value"], 2),
            top_positive_drivers=exp["top_positive_drivers"],
            top_negative_drivers=exp["top_negative_drivers"],
            ai_advice=advice,
        )
    except Exception as exc:
        logger.exception("Explainability pipeline failed")
        raise HTTPException(status_code=500, detail=f"Explain error: {exc}")