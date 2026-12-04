"""Structured logging setup.

Logs go to stdout as one JSON object per line so container runtimes and log
aggregators can parse them without a shipper-side grok pattern. A human-readable
``text`` format is available for local development.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from mlops_classifier.config import Settings, get_settings

_HANDLER_NAME = "mlops-classifier-stdout"

TEXT_FORMAT = "%(asctime)s %(levelname)-8s %(name)s | %(message)s"

# Attributes present on every LogRecord; anything else came from `extra=` and is
# promoted to a top-level field in the JSON payload.
_RESERVED_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "message",
        "module",
        "msecs",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


class JsonFormatter(logging.Formatter):
    """Render a log record as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialise ``record``, promoting ``extra`` keys to top-level fields."""
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        for key, value in record.__dict__.items():
            if key not in _RESERVED_RECORD_ATTRS and not key.startswith("_"):
                payload[key] = value

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)

        return json.dumps(payload, default=str)


def configure_logging(settings: Settings | None = None) -> None:
    """Install the stdout handler on the root logger.

    Idempotent: a previously installed handler is replaced rather than stacked,
    so repeated calls (module reloads, test setup, worker boots) do not duplicate
    output.
    """
    settings = settings or get_settings()

    root = logging.getLogger()
    for handler in [h for h in root.handlers if h.name == _HANDLER_NAME]:
        root.removeHandler(handler)
        handler.close()

    handler = logging.StreamHandler(sys.stdout)
    handler.name = _HANDLER_NAME
    handler.setFormatter(
        JsonFormatter() if settings.log_format == "json" else logging.Formatter(TEXT_FORMAT)
    )

    root.addHandler(handler)
    root.setLevel(settings.log_level)


def handler_installed() -> bool:
    """Whether this package's stdout handler is currently on the root logger."""
    return any(handler.name == _HANDLER_NAME for handler in logging.getLogger().handlers)


def reassert_logging(settings: Settings | None = None) -> bool:
    """Reinstall the handler if third-party code replaced the root configuration.

    ``logging.config.fileConfig`` replaces the root logger's handlers and resets
    its level. MLflow calls it from its Alembic migration scripts, so the first
    training run against a new SQL tracking store loses this package's log output
    from that point on -- precisely the run an operator is most likely to be
    watching. The root level is also lowered to ``WARNING``, which suppresses the
    INFO records that make up almost all of this project's logging.

    Returns whether a repair was needed, and does nothing when the handler is
    already present, so it is safe to call unconditionally.
    """
    if handler_installed():
        return False

    configure_logging(settings)
    return True


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger; call ``configure_logging`` once at startup."""
    return logging.getLogger(name)
