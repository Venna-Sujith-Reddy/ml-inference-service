"""FastAPI inference service.

Endpoints
    POST /v1/predict   batch prediction (validated, logged, monitored)
    GET  /v1/drift     current drift report
    GET  /v1/model     model card summary
    GET  /healthz      liveness (process is up)
    GET  /readyz       readiness (model loaded) - used by the load balancer
    GET  /metrics      Prometheus metrics (latency histograms, request counts, drift gauges)
"""
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from .config import Settings
from .logging_config import configure_logging, log_event
from .model_store import ModelBundle
from .monitoring import DriftMonitor
from .schemas import PredictRequest, PredictResponse

access_log = logging.getLogger("inference.access")
pred_log = logging.getLogger("inference.predictions")
app_log = logging.getLogger("inference.app")

LATENCY_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter("inference_requests_total", "HTTP requests", ["endpoint", "status"],
                                registry=self.registry)
        self.latency = Histogram("inference_request_latency_seconds", "End-to-end request latency",
                                 ["endpoint"], buckets=LATENCY_BUCKETS, registry=self.registry)
        self.model_latency = Histogram("inference_model_latency_seconds", "Model.predict() time only",
                                       buckets=LATENCY_BUCKETS, registry=self.registry)
        self.batch_size = Histogram("inference_batch_size", "Instances per request",
                                    buckets=(1, 2, 5, 10, 25, 50, 100, 256), registry=self.registry)
        self.predictions = Histogram("inference_prediction_value", "Predicted value ($100k)",
                                     buckets=(0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6), registry=self.registry)
        self.feature_psi = Gauge("feature_psi", "PSI of recent traffic vs training", ["feature"],
                                 registry=self.registry)
        self.prediction_psi = Gauge("prediction_psi", "PSI of recent predictions vs training",
                                    registry=self.registry)
        self.drift_detected = Gauge("drift_detected", "1 if any feature PSI exceeds threshold",
                                    registry=self.registry)
        self.drift_window = Gauge("drift_window_size", "Requests in the drift window", registry=self.registry)
        self.model_info = Gauge("model_info", "Loaded model version", ["version"], registry=self.registry)


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    settings = settings or Settings.from_env()
    configure_logging(settings.log_level, settings.prediction_log_path)
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        bundle = ModelBundle(settings.model_dir)
        app.state.bundle = bundle
        app.state.monitor = DriftMonitor(
            bundle.feature_names, bundle.card["drift_reference"], bundle.reference_X, bundle.reference_pred,
            window=settings.drift_window, min_samples=settings.drift_min_samples,
            psi_threshold=settings.drift_psi_threshold,
        )
        metrics.model_info.labels(version=bundle.version).set(1)
        log_event(app_log, logging.INFO, "model loaded", version=bundle.version)
        yield

    app = FastAPI(title="House value inference service", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.metrics = metrics
    app.state.bundle = None

    # ------------------------------------------------------------------ middleware
    @app.middleware("http")
    async def observe(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = request_id
        start = time.perf_counter()
        status = 500  # what we report if the handler raises something unhandled
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["x-request-id"] = request_id
            response.headers["x-process-time-ms"] = f"{(time.perf_counter() - start) * 1000:.3f}"
            return response
        finally:
            elapsed = time.perf_counter() - start
            route = request.scope.get("route")
            endpoint = route.path if route else "unmatched"  # template, not raw URL: bounded label cardinality
            if endpoint != "/metrics":
                metrics.requests.labels(endpoint=endpoint, status=str(status)).inc()
                metrics.latency.labels(endpoint=endpoint).observe(elapsed)
                log_event(access_log, logging.INFO, request_id=request_id, method=request.method, path=endpoint,
                          status=status, latency_ms=round(elapsed * 1000, 3))

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        errors = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    # ------------------------------------------------------------------ routes
    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz():
        if app.state.bundle is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        return {"status": "ready", "model_version": app.state.bundle.version}

    @app.get("/v1/model")
    def model_info():
        card = app.state.bundle.card
        return {k: card[k] for k in ("name", "version", "target", "feature_names", "metrics", "training")}

    @app.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest, request: Request):
        started = time.perf_counter()
        if len(req.instances) > settings.max_batch_size:
            raise HTTPException(status_code=413, detail=f"batch too large (max {settings.max_batch_size})")
        bundle: ModelBundle = app.state.bundle
        rows = np.array([[getattr(inst, f) for f in bundle.feature_names] for inst in req.instances],
                        dtype=np.float64)
        t0 = time.perf_counter()
        preds = bundle.predict(rows)
        model_secs = time.perf_counter() - t0

        app.state.monitor.record(rows, preds)
        metrics.model_latency.observe(model_secs)
        metrics.batch_size.observe(len(rows))
        for p in preds:
            metrics.predictions.observe(float(p))

        latency_ms = (time.perf_counter() - started) * 1000
        request_id = request.state.request_id
        log_event(pred_log, logging.INFO, request_id=request_id, model_version=bundle.version,
                  n=len(rows), model_ms=round(model_secs * 1000, 3), latency_ms=round(latency_ms, 3),
                  inputs=rows.round(4).tolist(), predictions=[round(float(p), 4) for p in preds])
        return PredictResponse(model_version=bundle.version, predictions=[float(p) for p in preds],
                               request_id=request_id, latency_ms=round(latency_ms, 3))

    @app.get("/v1/drift")
    def drift(fresh: bool = False):
        """Drift report. Results are cached for ~2s so scrapers can't hammer the CPU; pass ?fresh=true to recompute."""
        return app.state.monitor.report(force=fresh)

    @app.post("/v1/drift/reset", include_in_schema=False)
    def drift_reset():
        app.state.monitor.reset()
        return {"status": "reset"}

    @app.get("/metrics")
    def prometheus():
        report = app.state.monitor.report()
        metrics.drift_window.set(report["window_size"])
        metrics.drift_detected.set(1 if report["status"] == "drift" else 0)
        if report["features"]:
            for name, f in report["features"].items():
                metrics.feature_psi.labels(feature=name).set(f["psi"])
        else:
            # Not enough traffic in the window (e.g. right after /v1/drift/reset). Drop the per-feature
            # series instead of leaving the last values up, which would keep a dashboard showing old drift.
            metrics.feature_psi.clear()
        metrics.prediction_psi.set(report["prediction"]["psi"] if report["prediction"] else float("nan"))
        if report["status"] == "drift":
            log_event(app_log, logging.WARNING, "data drift detected", drifted_features=report["drifted_features"],
                      window=report["window_size"])
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app
