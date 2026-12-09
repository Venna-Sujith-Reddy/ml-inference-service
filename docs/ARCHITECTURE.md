# Architecture and design decisions

```
 client ──HTTP──▶ ALB ──▶ ECS task (uvicorn + FastAPI)
                           │  middleware: request id, timing, JSON access log, Prometheus metrics
                           │  POST /v1/predict: pydantic validation ─▶ model.predict ─▶ response
                           │       ├─ prediction log (JSON, stdout ─▶ CloudWatch)
                           │       └─ drift monitor ring buffer (last N requests)
                           └  GET /metrics, /v1/drift, /readyz, /healthz
```

## The model and its bundle
`training/train.py` trains a gradient-boosted regressor on California housing (test RMSE 0.447 vs 0.745 for
linear regression and 1.145 for "predict the mean"; units are $100k) and writes a *bundle*:
`model.joblib`, `model_card.json` (version = date + hash of the weights, metrics, feature schema, training
environment, and the drift reference bins) and `reference.npz` (a 2,000-row reference sample). The service
loads the bundle once at startup and runs a warm-up prediction, so the first real request does not pay
one-time initialisation costs, and `/readyz` returns 200 only after that.

**Why bake the model into the image:** a release is then one immutable, scannable artifact; rollback is
"deploy the previous tag". The cost is that a model update needs an image build. For frequent retraining, move
the bundle to S3 keyed by version and load it at startup (or on a signal), keeping the same bundle format.

## Request path
1. Middleware assigns/propagates `x-request-id`, starts a timer.
2. Pydantic rejects malformed or impossible inputs (wrong type, NaN/inf, out of physical range, unknown field)
   with 422. In-range but *unusual* inputs are accepted: they are the drift monitor's job, not the validator's.
3. Predict, record to the drift buffer, update histograms, write one JSON prediction record.
4. Response carries the model version, request id and server-side latency; headers carry `x-process-time-ms`.

`/v1/predict` is a plain `def`, so FastAPI runs it in a thread pool and the CPU-bound `predict` does not block
the event loop. `OMP_NUM_THREADS=1` avoids thread oversubscription on small CPU quotas.

## Observability
* **Latency:** Prometheus histograms for end-to-end request time (per route template, so label cardinality is
  bounded) and for `model.predict()` alone, so you can tell model time from framework/network time.
* **Request logging:** one JSON line per request (access log) and one per prediction (inputs, outputs, model
  version, latency). These are the raw material for offline drift analysis, debugging, and later labelling.
  *Privacy note:* logging full inputs is right for this public dataset; for personal data, log hashed ids or
  feature summaries instead.
* **Drift:** see below. Exposed as `/v1/drift`, Prometheus gauges and a log line that a CloudWatch metric
  filter turns into an alarm.

## Drift monitoring: design and limits
* **Statistic.** PSI over training-set deciles per feature, plus PSI on the prediction. Alert when any
  feature's PSI > 0.25. KS test vs the stored reference sample is reported but does not trigger alerts:
  at a window of 1,000 it is sensitive to differences nobody cares about.
* **Window.** The last 1,000 requests (configurable), minimum 200 before any verdict. Recording is O(1);
  stats are computed on demand and cached for 2 s (`?fresh=true` bypasses).
* **Validated behaviour** (`tests/test_drift.py`): clean traffic produces no alarm (false-alarm rate on 100
  clean 500-row windows <= 2%), a 1.8x shift in median income is caught with the other features quiet,
  and the window forgets old traffic once healthy traffic replaces it.
* **Known limits.** (1) The monitor is per process. With N tasks each sees ~1/N of the traffic; per-task
  windows are noisier and a shifted client may hit only some tasks. The production pattern is to ship the
  prediction logs (already structured) to S3/Firehose and compute drift in a scheduled job over *all*
  traffic; the in-process monitor is the fast first line. (2) It sees inputs and predictions, not labels,
  so it detects *input* shift, not accuracy decay. Accuracy needs delayed ground truth joined to the logged
  `request_id`. (3) PSI on 10 bins can miss small shifts in the tails and multi-feature (joint) shifts.

## Scaling
Stateless apart from the monitor buffer, so horizontal scaling is trivial (autoscaling on ALB requests per
target). Measured single-process capacity is in the README; a task's throughput ~ `1 / (per-request CPU time)`
per worker, so size tasks by CPU. Batching (`instances` list) amortises HTTP/validation overhead:
per-prediction cost falls steeply with batch size.

## Security notes
Non-root user, read-only root filesystem, no AWS permissions on the task role, input validation with
`extra="forbid"`, request-size cap (`MAX_BATCH_SIZE`). Not included: authN/Z, TLS, rate limiting (add at the
edge: API Gateway/WAF), which `docs/DEPLOY.md` lists as hardening items.
