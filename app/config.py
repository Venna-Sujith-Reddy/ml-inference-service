"""Runtime configuration, read from environment variables (12-factor style)."""
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    model_dir: Path
    drift_window: int  # most recent requests kept for drift statistics
    drift_min_samples: int  # don't report drift on fewer samples than this
    drift_psi_threshold: float  # PSI above this on any feature => drift alert
    max_batch_size: int
    prediction_log_path: Optional[str]  # also write prediction logs to this JSONL file
    log_level: str

    @staticmethod
    def from_env() -> "Settings":
        return Settings(
            model_dir=Path(os.environ.get("MODEL_DIR", ROOT / "artifacts")),
            drift_window=int(os.environ.get("DRIFT_WINDOW", "1000")),
            drift_min_samples=int(os.environ.get("DRIFT_MIN_SAMPLES", "200")),
            drift_psi_threshold=float(os.environ.get("DRIFT_PSI_THRESHOLD", "0.25")),
            max_batch_size=int(os.environ.get("MAX_BATCH_SIZE", "256")),
            prediction_log_path=os.environ.get("PREDICTION_LOG_PATH") or None,
            log_level=os.environ.get("LOG_LEVEL", "INFO"),
        )
