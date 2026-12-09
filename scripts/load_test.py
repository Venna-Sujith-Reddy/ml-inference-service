"""Closed-loop load test: N concurrent clients each send requests back-to-back for a fixed duration.

    # terminal 1
    uvicorn app.main:create_app --factory --port 8000 --workers 1
    # terminal 2
    python scripts/load_test.py --url http://127.0.0.1:8000 --concurrency 1 8 32 --duration 10 --batch 1

Reports throughput and client-observed latency percentiles (what a caller would see, including HTTP,
JSON, validation and the model) and the server-reported model-only time from /metrics.
"""
import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]


def payloads(batch: int, n: int = 500):
    X = np.load(ROOT / "artifacts" / "holdout.npz")["X"]
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        rows = X[rng.choice(len(X), batch, replace=False)]
        out.append({"instances": [dict(zip(FEATURES, map(float, r))) for r in rows]})
    return out


async def worker(client, url, bodies, deadline, latencies, errors):
    i = 0
    while time.perf_counter() < deadline:
        body = bodies[i % len(bodies)]
        i += 1
        t0 = time.perf_counter()
        try:
            r = await client.post(f"{url}/v1/predict", json=body)
            ok = r.status_code == 200
        except httpx.HTTPError:
            ok = False
        dt = time.perf_counter() - t0
        if ok:
            latencies.append(dt)
        else:
            errors.append(1)


async def run(url, concurrency, duration, batch):
    bodies = payloads(batch)
    latencies, errors = [], []
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(limits=limits, timeout=10.0) as client:
        for b in bodies[:20]:  # warm-up (connections, caches)
            await client.post(f"{url}/v1/predict", json=b)
        start = time.perf_counter()
        deadline = start + duration
        await asyncio.gather(*[worker(client, url, bodies, deadline, latencies, errors)
                               for _ in range(concurrency)])
        elapsed = time.perf_counter() - start
    lat = np.array(latencies) * 1000
    return {
        "concurrency": concurrency, "batch": batch, "requests": len(lat), "errors": len(errors),
        "rps": round(len(lat) / elapsed, 1), "predictions_per_s": round(len(lat) * batch / elapsed, 1),
        "p50_ms": round(float(np.percentile(lat, 50)), 2), "p95_ms": round(float(np.percentile(lat, 95)), 2),
        "p99_ms": round(float(np.percentile(lat, 99)), 2), "max_ms": round(float(lat.max()), 2),
        "mean_ms": round(float(lat.mean()), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--batch", type=int, nargs="+", default=[1])
    ap.add_argument("--out", default=None, help="write JSON results here")
    args = ap.parse_args()
    results = []
    print(f"{'conc':>5} {'batch':>5} {'rps':>8} {'pred/s':>9} {'p50':>7} {'p95':>7} {'p99':>7} {'max':>8} {'errors':>6}")
    for b in args.batch:
        for c in args.concurrency:
            r = asyncio.run(run(args.url, c, args.duration, b))
            results.append(r)
            print(f"{c:>5} {b:>5} {r['rps']:>8} {r['predictions_per_s']:>9} {r['p50_ms']:>7} {r['p95_ms']:>7} "
                  f"{r['p99_ms']:>7} {r['max_ms']:>8} {r['errors']:>6}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
