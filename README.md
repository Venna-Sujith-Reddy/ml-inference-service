# ML Inference Service

[![CI](https://github.com/Venna-Sujith-Reddy/ml-inference-service/actions/workflows/ci.yml/badge.svg)](https://github.com/Venna-Sujith-Reddy/ml-inference-service/actions/workflows/ci.yml) ![Python-FastAPI](https://img.shields.io/badge/Python-FastAPI-blue) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A FastAPI service that serves a gradient-boosted house-price model, with request validation, structured
prediction logging, Prometheus metrics, and an online **data-drift monitor** (PSI + KS test). It ships with a
Dockerfile, a docker-compose stack (service + Prometheus), Terraform for AWS (ECR, ECS Fargate, ALB,
autoscaling, CloudWatch alarms) and GitHub Actions CI plus a manual deploy workflow.

> **Deployment status, stated plainly:** the service, tests and load/drift experiments below were **run locally**.
> The Dockerfile, docker-compose file and Terraform were written and are checked in CI (`docker build`,
> container smoke test, `terraform validate`), but **I have not deployed this to AWS** and have not applied the
> Terraform in a real account. See [`docs/DEPLOY.md`](docs/DEPLOY.md).

## What it does

| Endpoint | Purpose |
|---|---|
| `POST /v1/predict` | Batch prediction (1-256 rows). Strict pydantic validation: unknown fields, NaN/inf and out-of-range values are rejected with 422. |
| `GET /v1/model` | Model version, training metrics, feature stats (the model card). |
| `GET /v1/drift` | PSI and KS statistics for each feature and for the predictions vs. the training reference. `?fresh=true` bypasses the 2 s cache. |
| `POST /v1/drift/reset` | Clears the monitoring window (e.g. after a retrain). |
| `GET /healthz`, `/readyz` | Liveness and readiness. |
| `GET /metrics` | Prometheus: request count and latency, model latency, per-feature PSI, `drift_detected`. |

Every prediction is written as a JSON log line (request id, model version, inputs, outputs, latency) so it can be
shipped to CloudWatch or replayed offline.

## Model

California housing (scikit-learn), `HistGradientBoostingRegressor`, 600 iterations, 14,035 training rows.
Held-out **test** metrics (from `artifacts/model_card.json`):

| Model | RMSE (x$100k) | R² |
|---|---|---|
| Predict the training mean | 1.145 | n/a |
| Linear regression | 0.745 | 0.576 |
| **HistGradientBoosting (served)** | **0.447** | **0.847** |

The model is a vehicle for the serving work and is not the point of the project. The artifacts (small) are committed so the
service runs immediately; `python training/train.py` rebuilds them.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q                                   # 27 tests
OMP_NUM_THREADS=1 uvicorn app.main:create_app --factory --port 8000

curl -s localhost:8000/v1/predict -H 'content-type: application/json' -d '{"instances":[
  {"MedInc":8.3,"HouseAge":41,"AveRooms":6.9,"AveBedrms":1.0,"Population":322,"AveOccup":2.5,"Latitude":37.88,"Longitude":-122.23}]}'

docker compose up --build                   # service on :8000, Prometheus on :9090 (not run by me; see note above)
```

Configuration is via environment variables (`MODEL_DIR`, `DRIFT_WINDOW`, `DRIFT_MIN_SAMPLES`,
`DRIFT_PSI_THRESHOLD`, `MAX_BATCH_SIZE`, `PREDICTION_LOG_PATH`, `LOG_LEVEL`).

## Measured performance (local, single worker)

`scripts/load_test.py`, 10 s per row, 1 uvicorn worker, `OMP_NUM_THREADS=1`, load generator **on the same laptop**
(Apple silicon, 10 cores), JSON logging and a prediction log file enabled. Raw data:
[`docs/load_test_results.json`](docs/load_test_results.json).

| Concurrency | Rows / request | Requests/s | Predictions/s | p50 | p99 |
|---|---|---|---|---|---|
| 1 | 1 | 383 | 383 | 2.6 ms | 3.1 ms |
| 8 | 1 | 242 | 242 | 32.7 ms | 50.8 ms |
| 32 | 1 | 230 | 230 | 132 ms | 360 ms |
| 8 | 10 | 237 | 2,374 | 33.5 ms | 45.4 ms |
| 8 | 100 | 147 | 14,665 | 54.1 ms | 74.6 ms |

How to read this:

- **Unloaded latency is about 2.6 ms.** Roughly 1.5 ms of that is the model (600 trees, measured in isolation with
  one OpenMP thread: 1.55 ms for one row, 2.8 ms for 100 rows). The rest is validation, logging and HTTP.
- **A single worker saturates at roughly 230-380 requests/s.** Beyond that, latency is queueing: at concurrency 8 the
  p50 is about 8 / 242 rps = 33 ms. Throughput actually *drops* under concurrency, which I attribute to thread
  hand-offs and GIL contention in the sync model call, but I did not profile it to confirm.
- **Batching helps a lot:** 100 rows per request gives about 60x the predictions/s of single-row requests.
- **Set `OMP_NUM_THREADS=1`.** With the default (all cores) a prediction took about 40 ms in my standalone test,
  regardless of batch size, versus 1.5-2.8 ms with one thread. The service's Dockerfile and docs set it for this reason.
- I also tried 4 uvicorn workers. It reached 484 rps at concurrency 8 but was erratic at concurrency 32, and I believe the
  single-process Python load generator was the bottleneck. **I do not claim a multi-worker scaling number.**
  The drift window is per process, which is another reason to prefer scaling out with ECS tasks and a shared log pipeline.
- These are laptop numbers with the client and server competing for the same CPU. They are not a capacity claim for AWS.

## Drift monitoring

`DriftMonitor` keeps the last `DRIFT_WINDOW` (1000) requests in a ring buffer (O(1) per request). On read it computes,
per feature and for the model output, the Population Stability Index against the training reference (bins from the
training quantiles) and a two-sample KS test. Status becomes `drift` when any feature's PSI exceeds 0.25
(`DRIFT_PSI_THRESHOLD`), and only once at least 200 samples are in the window.

`scripts/simulate_drift.py` replays 600 held-out rows, then the same rows with `MedInc` multiplied by 1.6 (a stand-in for an upstream
unit change). Actual output ([`docs/drift_simulation_output.txt`](docs/drift_simulation_output.txt)):

```
[healthy traffic] status=ok window=600 drifted=[]
   MedInc      PSI=0.022  KS p=0.36
   prediction  PSI=0.007  mean=2.127

[after MedInc x1.6] status=drift window=1000 drifted=['MedInc']
   MedInc      PSI=0.344  KS p=2.8e-39
   prediction  PSI=0.122  mean=2.462
```

Healthy traffic stays well under the 0.25 threshold, and the shifted feature trips it and nothing else does. This is a
synthetic shift on one feature; it shows the monitor works, not how it would behave on real production drift. Note the
prediction PSI (0.122) is below the threshold, so alerting on *input* features catches this shift while the output alone would not.

## Deployment design (not executed)

`infra/terraform` defines an ECR repository, an ECS Fargate service behind an ALB with request-count autoscaling, CloudWatch
alarms (5xx, p95 latency, data drift) and a log metric filter that turns the drift log line into an alarm. The
`deploy` workflow builds, pushes to ECR and runs `terraform apply` using GitHub OIDC (no long-lived keys); it is manual
(`workflow_dispatch`) and needs an IAM role you configure. See [`docs/DEPLOY.md`](docs/DEPLOY.md) and
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the design decisions and known gaps.

## Known limitations

- Not deployed to AWS; Docker and Terraform paths are validated in CI only.
- Drift state is in memory and per process; it resets on restart.
- No authentication on the endpoints (put it behind the ALB/API gateway).
- The model is a standard tabular benchmark; there is no model registry or retraining pipeline.

---

Built by [Sujith Venna](https://github.com/Venna-Sujith-Reddy) · [LinkedIn](https://linkedin.com/in/vennasujithreddy) · MIT licensed.
