"""Train the model served by this repo and write a versioned, self-describing artifact.

    python training/train.py                 # writes artifacts/{model.joblib, model_card.json, reference.npz}

Task: predict California median house value (in units of $100k) from 8 census-block features.
The artifact bundle contains everything the service needs *and* everything the drift monitor needs
(reference quantile bins and a reference sample drawn from the training distribution).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
N_BINS = 10


def reference_bins(values: np.ndarray, n_bins: int = N_BINS) -> dict:
    """Quantile bin edges (interior) and the expected share of training data in each bin."""
    edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1]))
    counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    return {"edges": edges.tolist(), "expected": (counts / counts.sum()).tolist()}


def main() -> None:
    os.environ.setdefault("SCIKIT_LEARN_DATA", str(ROOT / ".sk_data"))
    data = fetch_california_housing()
    X, y = data.data.astype(np.float64), data.target
    names = list(data.feature_names)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.15, random_state=1)

    t0 = time.time()
    model = HistGradientBoostingRegressor(
        max_iter=600, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=20,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=25, random_state=0,
    ).fit(X_fit, y_fit)
    train_secs = time.time() - t0

    def report(m, Xs, ys):
        p = m.predict(Xs)
        return {"rmse": float(np.sqrt(mean_squared_error(ys, p))), "mae": float(mean_absolute_error(ys, p)),
                "r2": float(r2_score(ys, p))}

    baseline_linear = LinearRegression().fit(X_fit, y_fit)
    card = {
        "name": "california-housing-hgb",
        "target": "median_house_value (units of $100k)",
        "feature_names": names,
        "metrics": {
            "validation": report(model, X_val, y_val),
            "test": report(model, X_test, y_test),
            "baselines_test": {
                "predict_train_mean": {"rmse": float(np.sqrt(mean_squared_error(y_test, np.full_like(y_test, y_fit.mean()))))},
                "linear_regression": report(baseline_linear, X_test, y_test),
            },
        },
        "training": {
            "n_train_rows": int(len(X_fit)), "n_iterations_used": int(model.n_iter_),
            "seconds": round(train_secs, 2),
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sklearn": sklearn.__version__, "python": platform.python_version(),
        },
        "feature_stats": {
            n: {"mean": float(X_fit[:, i].mean()), "std": float(X_fit[:, i].std()),
                "p01": float(np.quantile(X_fit[:, i], 0.01)), "p99": float(np.quantile(X_fit[:, i], 0.99))}
            for i, n in enumerate(names)
        },
        "drift_reference": {n: reference_bins(X_fit[:, i]) for i, n in enumerate(names)},
    }
    train_preds = model.predict(X_fit)
    card["drift_reference"]["__prediction__"] = reference_bins(train_preds)

    rng = np.random.default_rng(0)
    sample_idx = rng.choice(len(X_fit), size=2000, replace=False)
    ARTIFACTS.mkdir(exist_ok=True)
    # Held-out rows the model never saw: used by tests, the load test and the drift simulation as
    # "realistic production traffic".
    hold = rng.choice(len(X_test), size=3000, replace=False)
    np.savez_compressed(ARTIFACTS / "holdout.npz", X=X_test[hold], y=y_test[hold])
    joblib.dump(model, ARTIFACTS / "model.joblib", compress=3)
    np.savez_compressed(ARTIFACTS / "reference.npz", X=X_fit[sample_idx], pred=train_preds[sample_idx])
    digest = hashlib.sha256((ARTIFACTS / "model.joblib").read_bytes()).hexdigest()[:12]
    card["version"] = f"{datetime.now(timezone.utc):%Y%m%d}-{digest}"
    card["sha256_prefix"] = digest
    (ARTIFACTS / "model_card.json").write_text(json.dumps(card, indent=2))

    print(json.dumps({"version": card["version"], "test": card["metrics"]["test"],
                      "baselines": card["metrics"]["baselines_test"]}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
