"""Loads the model bundle (model + card + drift reference) and runs predictions."""
import json
from pathlib import Path
from typing import List

import joblib
import numpy as np


class ModelBundle:
    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        self.model = joblib.load(self.model_dir / "model.joblib")
        self.card = json.loads((self.model_dir / "model_card.json").read_text())
        ref = np.load(self.model_dir / "reference.npz")
        self.reference_X, self.reference_pred = ref["X"], ref["pred"]
        self.feature_names: List[str] = self.card["feature_names"]
        self.version: str = self.card["version"]
        # Warm-up: the first predict call pays one-time costs (thread pools, lazy init).
        self.predict(self.reference_X[:1])

    def predict(self, rows: np.ndarray) -> np.ndarray:
        return self.model.predict(rows)
