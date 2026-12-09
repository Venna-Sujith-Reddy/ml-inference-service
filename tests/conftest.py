import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402

FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]


def make_settings(tmp_path, **overrides):
    base = dict(model_dir=ROOT / "artifacts", drift_window=1000, drift_min_samples=200,
                drift_psi_threshold=0.25, max_batch_size=256,
                prediction_log_path=str(tmp_path / "predictions.jsonl"), log_level="WARNING")
    base.update(overrides)
    return Settings(**base)


@pytest.fixture()
def client(tmp_path):
    app = create_app(make_settings(tmp_path))
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def reference_rows():
    """Held-out rows (never seen in training): stand-in for healthy production traffic."""
    return np.load(ROOT / "artifacts" / "holdout.npz")["X"]


def rows_to_payload(rows):
    return {"instances": [dict(zip(FEATURES, map(float, r))) for r in rows]}


GOOD_ROW = {"MedInc": 3.5, "HouseAge": 28, "AveRooms": 5.4, "AveBedrms": 1.1, "Population": 1400,
            "AveOccup": 3.0, "Latitude": 34.2, "Longitude": -118.4}
