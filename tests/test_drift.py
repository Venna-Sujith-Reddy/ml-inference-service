import numpy as np
import pytest

from app.monitoring import binned_share, psi
from conftest import FEATURES, rows_to_payload


def test_psi_is_zero_for_identical_and_grows_with_shift():
    e = np.full(10, 0.1)
    assert psi(e, e) == pytest.approx(0.0, abs=1e-12)
    mild = np.array([0.13, 0.12, 0.11, 0.1, 0.1, 0.1, 0.09, 0.09, 0.08, 0.08])
    strong = np.array([0.3, 0.2, 0.15, 0.1, 0.08, 0.06, 0.04, 0.03, 0.02, 0.02])
    assert 0 < psi(e, mild) < 0.1 < 0.25 < psi(e, strong)


def test_psi_handles_empty_bins():
    assert np.isfinite(psi(np.full(5, 0.2), np.array([0.0, 0.0, 0.5, 0.5, 0.0])))


def test_binned_share_sums_to_one():
    s = binned_share(np.random.default_rng(0).normal(size=1000), [-1.0, 0.0, 1.0])
    assert s.sum() == pytest.approx(1.0) and len(s) == 4


def _send(client, rows, chunk=100):
    for i in range(0, len(rows), chunk):
        assert client.post("/v1/predict", json=rows_to_payload(rows[i:i + chunk])).status_code == 200


def test_insufficient_data_before_min_samples(client, reference_rows):
    _send(client, reference_rows[:50])
    assert client.get("/v1/drift").json()["status"] == "insufficient_data"


def test_no_alert_for_in_distribution_traffic(client, reference_rows):
    rng = np.random.default_rng(1)
    _send(client, reference_rows[rng.choice(len(reference_rows), 800, replace=False)])
    rep = client.get("/v1/drift").json()
    assert rep["status"] == "ok", rep["drifted_features"]
    assert max(f["psi"] for f in rep["features"].values()) < 0.1


def test_alert_when_income_distribution_shifts(client, reference_rows):
    shifted = reference_rows[:800].copy()
    shifted[:, FEATURES.index("MedInc")] *= 1.8  # e.g. an upstream unit/currency change
    shifted[:, FEATURES.index("MedInc")] = np.clip(shifted[:, FEATURES.index("MedInc")], 0, 50)
    _send(client, shifted)
    rep = client.get("/v1/drift").json()
    assert rep["status"] == "drift"
    assert "MedInc" in rep["drifted_features"]
    assert rep["features"]["MedInc"]["ks_pvalue"] < 1e-6
    assert "Latitude" not in rep["drifted_features"]  # untouched features stay quiet
    assert rep["prediction"]["psi"] > 0  # outputs moved too
    text = client.get("/metrics").text
    assert "drift_detected 1.0" in text
    assert 'feature_psi{feature="MedInc"}' in text


def test_window_forgets_old_traffic(tmp_path, reference_rows):
    from fastapi.testclient import TestClient

    from app.main import create_app
    from conftest import make_settings

    app = create_app(make_settings(tmp_path, drift_window=400, drift_min_samples=200))
    with TestClient(app) as c:
        shifted = reference_rows[:400].copy()
        shifted[:, FEATURES.index("HouseAge")] = 5.0  # everything brand new
        _send(c, shifted)
        assert c.get("/v1/drift?fresh=true").json()["status"] == "drift"
        _send(c, reference_rows[400:800])  # healthy traffic fully replaces the window
        assert c.get("/v1/drift?fresh=true").json()["status"] == "ok"


def test_false_alarm_rate_on_clean_windows(reference_rows):
    """Across many clean 500-sample windows the PSI alert should essentially never fire."""
    import json
    from pathlib import Path

    from app.monitoring import DriftMonitor

    card = json.loads((Path(__file__).resolve().parents[1] / "artifacts" / "model_card.json").read_text())
    ref = np.load(Path(__file__).resolve().parents[1] / "artifacts" / "reference.npz")
    import joblib

    model = joblib.load(Path(__file__).resolve().parents[1] / "artifacts" / "model.joblib")
    hold = reference_rows
    rng = np.random.default_rng(3)
    alarms = 0
    trials = 100
    for _ in range(trials):
        mon = DriftMonitor(card["feature_names"], card["drift_reference"], ref["X"], ref["pred"],
                           window=500, min_samples=200)
        idx = rng.choice(len(hold), 500, replace=False)
        mon.record(hold[idx], model.predict(hold[idx]))
        alarms += mon.report(force=True)["status"] == "drift"
    assert alarms / trials <= 0.02


def test_reset_clears_stale_drift_metrics(client, reference_rows):
    shifted = reference_rows[:800].copy()
    shifted[:, FEATURES.index("MedInc")] = np.clip(shifted[:, FEATURES.index("MedInc")] * 1.8, 0, 50)
    _send(client, shifted)
    text = client.get("/metrics").text
    assert "drift_detected 1.0" in text and 'feature_psi{feature="MedInc"}' in text

    assert client.post("/v1/drift/reset").json() == {"status": "reset"}
    text = client.get("/metrics").text
    assert "drift_detected 0.0" in text
    assert "drift_window_size 0.0" in text
    assert "feature_psi{" not in text  # old per-feature PSI values are gone, not frozen
    assert "prediction_psi NaN" in text
    assert client.get("/v1/drift").json()["status"] == "insufficient_data"


def test_report_racing_a_reset_is_not_cached(reference_rows, monkeypatch):
    """A report computed from pre-reset traffic must not be served from the cache after reset()."""
    import json
    from pathlib import Path

    import joblib

    import app.monitoring as monitoring
    from app.monitoring import DriftMonitor

    root = Path(__file__).resolve().parents[1]
    card = json.loads((root / "artifacts" / "model_card.json").read_text())
    ref = np.load(root / "artifacts" / "reference.npz")
    model = joblib.load(root / "artifacts" / "model.joblib")
    mon = DriftMonitor(card["feature_names"], card["drift_reference"], ref["X"], ref["pred"],
                       window=500, min_samples=200, cache_seconds=60.0)
    rows = reference_rows[:500]
    mon.record(rows, model.predict(rows))

    real_ks = monitoring.stats.ks_2samp
    calls = {"n": 0}

    def ks_that_resets_midway(a, b):
        calls["n"] += 1
        if calls["n"] == 1:
            mon.reset()  # another request resets the window while statistics are being computed
        return real_ks(a, b)

    monkeypatch.setattr(monitoring.stats, "ks_2samp", ks_that_resets_midway)
    stale = mon.report(force=True)
    assert stale["window_size"] == 500  # the in-flight report still describes the old window
    monkeypatch.setattr(monitoring.stats, "ks_2samp", real_ks)

    after = mon.report()  # not forced: would hit the cache if the stale report had been stored
    assert after["status"] == "insufficient_data"
    assert after["window_size"] == 0
