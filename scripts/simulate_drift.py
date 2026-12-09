"""Replay healthy, then drifted, traffic against a running service and show the monitor reacting.

    python scripts/simulate_drift.py --url http://127.0.0.1:8000

Phase 1: 600 held-out (healthy) rows. Phase 2: the same rows with median income scaled by 1.6
(a stand-in for an upstream unit change / population shift). Prints the drift report after each phase
and the share of the window that has to be replaced before the alert fires.
"""
import argparse
import sys
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]


def send(client, url, rows, chunk=50):
    for i in range(0, len(rows), chunk):
        body = {"instances": [dict(zip(FEATURES, map(float, r))) for r in rows[i:i + chunk]]}
        client.post(f"{url}/v1/predict", json=body).raise_for_status()


def summarize(client, url, label):
    rep = client.get(f"{url}/v1/drift", params={"fresh": "true"}).json()
    print(f"\n[{label}] status={rep['status']} window={rep['window_size']} drifted={rep['drifted_features']}")
    for name, f in sorted(rep.get("features", {}).items(), key=lambda kv: -kv[1]["psi"])[:3]:
        print(f"   {name:<11} PSI={f['psi']:.3f}  KS p={f['ks_pvalue']:.2g}")
    if rep.get("prediction"):
        print(f"   prediction  PSI={rep['prediction']['psi']:.3f}  mean={rep['prediction']['mean']:.3f}")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--scale", type=float, default=1.6)
    args = ap.parse_args()
    X = np.load(ROOT / "artifacts" / "holdout.npz")["X"]
    with httpx.Client(timeout=10) as c:
        c.post(f"{args.url}/v1/drift/reset")
        send(c, args.url, X[:600])
        summarize(c, args.url, "healthy traffic")
        shifted = X[600:1200].copy()
        shifted[:, FEATURES.index("MedInc")] = np.clip(shifted[:, FEATURES.index("MedInc")] * args.scale, 0, 50)
        send(c, args.url, shifted)
        rep = summarize(c, args.url, f"after MedInc x{args.scale}")
        print("\nPrometheus gauges:")
        for line in c.get(f"{args.url}/metrics").text.splitlines():
            if line.startswith(("drift_detected", "prediction_psi", 'feature_psi{feature="MedInc"')):
                print("  ", line)
    return 0 if rep["status"] == "drift" else 1


if __name__ == "__main__":
    sys.exit(main())
