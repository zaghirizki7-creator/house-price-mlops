import time
import uuid
from contextlib import asynccontextmanager

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from mlflow import MlflowClient
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from app.schemas import HouseFeatures, PredictionResponse
from src.utils.config import load_config
from src.utils.logger import get_logger

log = get_logger("api")
cfg = load_config()
mlflow.set_tracking_uri(cfg["tracking_uri"])
state = {"model": None, "version": None}

REQUESTS = Counter("api_requests_total", "Jumlah request", ["endpoint", "status"])
LATENCY = Histogram("api_request_latency_seconds", "Latency request", ["endpoint"])
PRICE = Histogram("predicted_price_usd", "Sebaran prediksi",
                  buckets=(100e3, 150e3, 200e3, 250e3, 300e3, 400e3, 500e3))
AREA = Histogram("input_grlivarea", "Sebaran GrLivArea",
                 buckets=(1000, 1250, 1500, 1750, 2000, 2500, 3000, 4000))
MODEL_VERSION = Gauge("model_version", "Versi model yang melayani")


def load_champion():
    name = cfg["model_name"]
    version = MlflowClient().get_model_version_by_alias(name, "champion").version
    state["model"] = mlflow.pyfunc.load_model(f"models:/{name}/{version}")
    state["version"] = str(version)
    MODEL_VERSION.set(int(version))
    log.info("model_loaded", extra={"fields": {"version": version}})


@asynccontextmanager
async def lifespan(app):
    try:
        load_champion()
    except Exception as err:
        log.error("model_load_failed", extra={"fields": {"error": str(err)[:200]}})
    yield


app = FastAPI(title="House Price API", lifespan=lifespan)


@app.middleware("http")
async def observe(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    path = request.url.path
    if path in ("/health", "/predict", "/admin/reload"):
        REQUESTS.labels(endpoint=path, status=str(response.status_code)).inc()
        LATENCY.labels(endpoint=path).observe(time.perf_counter() - start)
    return response


@app.get("/health")
def health():
    status = "ok" if state["model"] else "degraded"
    return {"status": status, "model_version": state["version"]}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HouseFeatures):
    if state["model"] is None:
        raise HTTPException(503, "Model belum tersedia")
    request_id = uuid.uuid4().hex[:12]
    start = time.perf_counter()
    try:
        price = float(state["model"].predict(pd.DataFrame([features.model_dump()]))[0])
    except Exception:
        log.exception("prediction_failed", extra={"fields": {"request_id": request_id}})
        raise HTTPException(500, "Prediksi gagal")
    log.info("prediction", extra={"fields": {
        "request_id": request_id,
        "model_version": state["version"],
        "features": features.model_dump(),
        "prediction": round(price),
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }})
    PRICE.observe(price)
    AREA.observe(features.GrLivArea)
    return PredictionResponse(predicted_price=round(price), model_version=state["version"],
                              request_id=request_id)


@app.post("/admin/reload")
def reload_model():
    try:
        load_champion()
    except Exception as err:
        raise HTTPException(503, f"Gagal memuat model: {err.__class__.__name__}")
    return {"model_version": state["version"]}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)