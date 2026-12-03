"""Behaviour of the structured logging setup."""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest

from mlops_classifier.config import Settings
from mlops_classifier.logging_config import _HANDLER_NAME, configure_logging, get_logger

pytestmark = pytest.mark.usefixtures("_restore_root_logger")


def settings_for(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)


def emit(capsys: pytest.CaptureFixture[str], **overrides: object) -> list[dict[str, Any]]:
    """Configure logging, emit one record, and return the parsed JSON lines."""
    configure_logging(settings_for(**overrides))
    get_logger("test.logger").info("model loaded", extra={"model_version": "1.2.3"})

    out = capsys.readouterr().out.strip()
    return [json.loads(line) for line in out.splitlines() if line]


def test_json_output_contains_structured_fields(capsys: pytest.CaptureFixture[str]) -> None:
    (record,) = emit(capsys)

    assert record["level"] == "INFO"
    assert record["logger"] == "test.logger"
    assert record["message"] == "model loaded"
    assert record["function"] == "emit"
    assert record["timestamp"].endswith("+00:00")
    assert isinstance(record["line"], int)


def test_extra_fields_are_promoted_to_top_level(capsys: pytest.CaptureFixture[str]) -> None:
    (record,) = emit(capsys)

    assert record["model_version"] == "1.2.3"


def test_text_format_is_not_json(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(settings_for(log_format="text"))
    get_logger("test.logger").warning("degraded")

    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "degraded" in out
    with pytest.raises(json.JSONDecodeError):
        json.loads(out)


def test_log_level_filters_lower_severity(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(settings_for(log_level="WARNING"))
    logger = get_logger("test.logger")
    logger.info("hidden")
    logger.error("visible")

    records = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert [r["message"] for r in records] == ["visible"]


def test_exceptions_are_serialised(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(settings_for())
    try:
        raise RuntimeError("model artifact missing")
    except RuntimeError:
        get_logger("test.logger").exception("startup failed")

    (record,) = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert record["level"] == "ERROR"
    assert "RuntimeError: model artifact missing" in record["exception"]


def test_stack_info_is_serialised(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(settings_for())
    get_logger("test.logger").info("slow path taken", stack_info=True)

    (record,) = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert "Stack (most recent call last)" in record["stack"]


def test_repeated_configuration_does_not_duplicate_handlers() -> None:
    configure_logging(settings_for())
    configure_logging(settings_for())

    installed = [h for h in logging.getLogger().handlers if h.name == _HANDLER_NAME]
    assert len(installed) == 1


def test_configure_logging_falls_back_to_process_settings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    configure_logging()

    get_logger("test.logger").debug("verbose detail")
    assert "verbose detail" in capsys.readouterr().out
