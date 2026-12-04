"""Behaviour of the structured logging setup."""

from __future__ import annotations

import json
import logging
import logging.config
from pathlib import Path
from typing import Any

import pytest

from mlops_classifier.config import Settings
from mlops_classifier.logging_config import (
    _HANDLER_NAME,
    configure_logging,
    get_logger,
    handler_installed,
    reassert_logging,
)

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


# --- Recovery from third-party logging reconfiguration ------------------------


def clobber_root_logging(tmp_path: Path) -> None:
    """Reproduce what MLflow's Alembic migrations do to the root logger.

    ``mlflow/store/db_migrations/env.py`` calls
    ``fileConfig(..., disable_existing_loggers=False)``, so existing loggers keep
    working -- but ``fileConfig`` still replaces the root logger's handlers and
    resets its level, which is what actually silenced training output. The flag is
    passed here deliberately: with the default ``True`` the test would pass for
    the wrong reason, by exercising a mechanism MLflow does not trigger.
    """
    config = tmp_path / "alembic-like.ini"
    config.write_text(
        "[loggers]\nkeys=root\n\n"
        "[handlers]\nkeys=console\n\n"
        "[formatters]\nkeys=generic\n\n"
        "[logger_root]\nlevel=WARN\nhandlers=console\nqualname=\n\n"
        "[handler_console]\nclass=StreamHandler\nargs=(sys.stderr,)\n"
        "level=NOTSET\nformatter=generic\n\n"
        "[formatter_generic]\nformat=%(levelname)s %(message)s\n",
        encoding="utf-8",
    )
    logging.config.fileConfig(str(config), disable_existing_loggers=False)


def test_mlflow_style_migration_breaks_logging(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Characterise the bug, so the repair below is demonstrably necessary."""
    configure_logging(settings_for())
    assert handler_installed() is True

    clobber_root_logging(tmp_path)

    assert handler_installed() is False
    assert logging.getLogger().level == logging.WARNING

    get_logger("mlops_classifier.train").info("swallowed")
    assert "swallowed" not in capsys.readouterr().out


def test_reassert_logging_restores_output_after_a_migration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(settings_for())
    clobber_root_logging(tmp_path)

    assert reassert_logging(settings_for()) is True
    assert handler_installed() is True
    assert logging.getLogger().level == logging.INFO

    get_logger("mlops_classifier.train").info("visible again")
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["message"] == "visible again"


def test_reassert_logging_is_a_noop_when_the_handler_is_intact() -> None:
    configure_logging(settings_for())
    before = list(logging.getLogger().handlers)

    assert reassert_logging(settings_for()) is False
    assert logging.getLogger().handlers == before
