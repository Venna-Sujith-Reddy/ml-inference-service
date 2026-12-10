"""Online data-drift monitoring.

The service remembers the last ``window`` requests and compares their feature distributions to the
training distribution using two complementary statistics:

* **PSI** (Population Stability Index) over the training-set decile bins. PSI < 0.1 is stable,
  0.1-0.25 is a moderate shift, > 0.25 is a significant shift (industry rule of thumb). The alert
  fires on PSI because it measures *how much* the distribution moved and does not become hypersensitive
  as the window grows.
* **Two-sample Kolmogorov-Smirnov** against a stored reference sample, reported for context. With large
  windows KS flags tiny, practically irrelevant shifts, so it informs but does not trigger the alert.

Prediction drift (PSI of model outputs) is tracked the same way; it moves when inputs move in ways
the model is sensitive to.

Recording a request is O(1) (a deque append under a lock). Statistics are computed on demand
(scrape / ``/v1/drift``) and cached, so they never sit on the prediction hot path.
"""
import threading
import time
from collections import deque
from typing import Dict, List, Optional

import numpy as np
from scipy import stats

_EPS = 1e-4  # avoids log(0) / division by zero for empty bins


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(np.asarray(expected, dtype=float), _EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), _EPS, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def binned_share(values: np.ndarray, edges: List[float]) -> np.ndarray:
    idx = np.searchsorted(np.asarray(edges), values, side="right")
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
    return counts / counts.sum()


class DriftMonitor:
    def __init__(self, feature_names: List[str], reference: Dict[str, dict], reference_X: np.ndarray,
                 reference_pred: np.ndarray, window: int = 1000, min_samples: int = 200,
                 psi_threshold: float = 0.25, cache_seconds: float = 2.0):
        self.feature_names = feature_names
        self.reference = reference
        self.reference_X = reference_X
        self.reference_pred = reference_pred
        self.min_samples = min_samples
        self.psi_threshold = psi_threshold
        self._buf_x: deque = deque(maxlen=window)
        self._buf_p: deque = deque(maxlen=window)
        self._lock = threading.Lock()
        self._cache: Optional[dict] = None
        self._cache_at = 0.0
        self._cache_seconds = cache_seconds
        self._seen = 0
        # Bumped by reset(). A report that was being computed when reset() ran describes traffic that
        # no longer counts, so it must not be cached (see report()).
        self._generation = 0

    def record(self, rows: np.ndarray, preds: np.ndarray) -> None:
        with self._lock:
            for r, p in zip(rows, preds):
                self._buf_x.append(r)
                self._buf_p.append(p)
            self._seen += len(rows)

    def reset(self) -> None:
        with self._lock:
            self._buf_x.clear()
            self._buf_p.clear()
            self._cache = None
            self._generation += 1

    @property
    def total_seen(self) -> int:
        return self._seen

    def report(self, force: bool = False) -> dict:
        now = time.monotonic()
        with self._lock:
            if not force and self._cache is not None and now - self._cache_at < self._cache_seconds:
                return self._cache
            X = np.array(self._buf_x) if self._buf_x else np.empty((0, len(self.feature_names)))
            P = np.array(self._buf_p)
            generation = self._generation
        n = len(X)
        base = {"window_size": n, "psi_threshold": self.psi_threshold}
        if n < self.min_samples:
            result = {**base, "status": "insufficient_data", "drifted_features": [], "features": {},
                      "prediction": {}}
        else:
            feats, drifted = {}, []
            for i, name in enumerate(self.feature_names):
                ref = self.reference[name]
                p = psi(ref["expected"], binned_share(X[:, i], ref["edges"]))
                ks = stats.ks_2samp(X[:, i], self.reference_X[:, i])
                is_drift = p > self.psi_threshold
                feats[name] = {"psi": p, "ks_statistic": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
                               "drifted": is_drift}
                if is_drift:
                    drifted.append(name)
            pref = self.reference["__prediction__"]
            pp = psi(pref["expected"], binned_share(P, pref["edges"]))
            ks = stats.ks_2samp(P, self.reference_pred)
            result = {
                **base, "status": "drift" if drifted else "ok", "drifted_features": drifted, "features": feats,
                "prediction": {"psi": pp, "ks_statistic": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
                               "drifted": pp > self.psi_threshold, "mean": float(P.mean())},
            }
        with self._lock:
            # Statistics are computed outside the lock. If reset() ran meanwhile, caching this result would
            # keep serving pre-reset drift for up to cache_seconds, so only cache it if nothing changed.
            if generation == self._generation:
                self._cache, self._cache_at = result, now
        return result
