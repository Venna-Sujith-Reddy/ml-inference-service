"""Structured (JSON-lines) logging so logs are machine-parseable in CloudWatch / any log pipeline."""
import json
import logging
import sys
import time
from logging.handlers import RotatingFileHandler
from typing import Optional


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
        }
        msg = record.getMessage()
        extra = getattr(record, "event", None)
        if isinstance(extra, dict):
            payload.update(extra)
            if msg:
                payload["msg"] = msg
        else:
            payload["msg"] = msg
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", prediction_log_path: Optional[str] = None) -> None:
    root = logging.getLogger("inference")
    root.setLevel(level.upper())
    root.propagate = False
    for h in list(root.handlers):
        root.removeHandler(h)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    # Prediction records are *data* (an audit / monitoring trail), not diagnostics, so they are always
    # emitted at INFO regardless of LOG_LEVEL.
    pred = logging.getLogger("inference.predictions")
    pred.setLevel(logging.INFO)
    for h in list(pred.handlers):
        pred.removeHandler(h)
        h.close()
    if prediction_log_path:
        fh = RotatingFileHandler(prediction_log_path, maxBytes=50_000_000, backupCount=5)
        fh.setFormatter(JsonFormatter())
        pred.addHandler(fh)


def log_event(logger: logging.Logger, level: int, message: str = "", **fields) -> None:
    logger.log(level, message, extra={"event": fields})
