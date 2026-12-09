import json

import numpy as np
import pytest

from conftest import FEATURES, GOOD_ROW, rows_to_payload


def test_health_and_readiness(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    r = client.get("/readyz")
    assert r.status_code == 200 and r.json()["status"] == "ready"


def test_predict_single(client):
    r = client.post("/v1/predict", json={"instances": [GOOD_ROW]})
    assert r.status_code == 200
    body = r.json()
    assert len(body["predictions"]) == 1
    assert 0.1 < body["predictions"][0] < 6.0  # inside the label range of the data
    assert body["model_version"] and body["request_id"]
    assert r.headers["x-request-id"] == body["request_id"]
    assert float(r.headers["x-process-time-ms"]) > 0


def test_predict_batch_matches_single_calls(client):
    rows = [dict(GOOD_ROW, MedInc=m) for m in (1.0, 3.0, 6.0, 9.0)]
    batch = client.post("/v1/predict", json={"instances": rows}).json()["predictions"]
    singles = [client.post("/v1/predict", json={"instances": [r]}).json()["predictions"][0] for r in rows]
    assert batch == pytest.approx(singles)
    assert batch == sorted(batch)  # richer neighbourhoods are predicted to cost more


def test_request_id_is_propagated(client):
    r = client.post("/v1/predict", json={"instances": [GOOD_ROW]}, headers={"x-request-id": "abc-123"})
    assert r.json()["request_id"] == "abc-123"


@pytest.mark.parametrize("mutation", [
    lambda r: r.pop("MedInc"),                       # missing field
    lambda r: r.update(MedInc="a lot"),              # wrong type
    lambda r: r.update(MedInc=-1),                   # out of range
    lambda r: r.update(Latitude=89.0),               # not California
    lambda r: r.update(extra_field=1),               # unknown field (typo protection)
    lambda r: r.update(Population=1e12),             # absurd value
])
def test_invalid_inputs_are_rejected_with_422(client, mutation):
    row = dict(GOOD_ROW)
    mutation(row)
    r = client.post("/v1/predict", json={"instances": [row]})
    assert r.status_code == 422
    assert r.json()["detail"]


def test_empty_and_oversized_batches(client):
    assert client.post("/v1/predict", json={"instances": []}).status_code == 422
    big = {"instances": [GOOD_ROW] * 257}
    assert client.post("/v1/predict", json=big).status_code == 413


def test_nan_is_rejected(client):
    raw = json.dumps({"instances": [dict(GOOD_ROW, MedInc=float("nan"))]})
    r = client.post("/v1/predict", content=raw, headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_model_endpoint_exposes_card(client):
    body = client.get("/v1/model").json()
    assert body["feature_names"] == FEATURES
    assert body["metrics"]["test"]["r2"] > 0.8


def test_metrics_endpoint_has_latency_and_counts(client):
    for _ in range(5):
        client.post("/v1/predict", json={"instances": [GOOD_ROW]})
    client.post("/v1/predict", json={"instances": []})  # one 422
    text = client.get("/metrics").text
    assert 'inference_requests_total{endpoint="/v1/predict",status="200"} 5.0' in text
    assert 'inference_requests_total{endpoint="/v1/predict",status="422"} 1.0' in text
    assert "inference_request_latency_seconds_bucket" in text
    assert "inference_model_latency_seconds_count 5.0" in text
    assert "model_info{version=" in text


def test_request_and_prediction_logging(client, tmp_path):
    client.post("/v1/predict", json={"instances": [GOOD_ROW]}, headers={"x-request-id": "log-me"})
    for h in __import__("logging").getLogger("inference.predictions").handlers:
        h.flush()
    lines = [json.loads(l) for l in (tmp_path / "predictions.jsonl").read_text().splitlines()]
    rec = next(l for l in lines if l.get("request_id") == "log-me")
    assert rec["n"] == 1 and len(rec["predictions"]) == 1 and len(rec["inputs"][0]) == len(FEATURES)
    assert rec["model_version"] and rec["latency_ms"] >= rec["model_ms"]


def test_unknown_route_is_404_and_counted_without_label_explosion(client):
    assert client.get("/nope/123").status_code == 404
    assert client.get("/nope/456").status_code == 404
    text = client.get("/metrics").text
    assert 'endpoint="unmatched"' in text
    assert "/nope/123" not in text


def test_predictions_are_deterministic(client):
    a = client.post("/v1/predict", json={"instances": [GOOD_ROW]}).json()["predictions"]
    b = client.post("/v1/predict", json={"instances": [GOOD_ROW]}).json()["predictions"]
    assert a == b
