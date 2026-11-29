import json
import logging

from app.core.logging import JsonFormatter, configure_logging


def _format(record: logging.LogRecord) -> dict:
    return json.loads(JsonFormatter().format(record))


def test_json_formatter_includes_extras_and_handles_unserialisable_values() -> None:
    record = logging.makeLogRecord(
        {"name": "x", "levelname": "INFO", "msg": "hello %s", "args": ("world",),
         "provider": "ollama", "obj": object()}
    )

    payload = _format(record)

    assert payload["message"] == "hello world"
    assert payload["provider"] == "ollama"
    assert payload["obj"].startswith("<object object")
    assert {"timestamp", "level", "logger"} <= payload.keys()


def test_json_formatter_includes_exception() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        import sys

        record = logging.makeLogRecord({"msg": "failed", "exc_info": sys.exc_info()})

    assert "ValueError: boom" in _format(record)["exception"]


def test_configure_logging_routes_uvicorn_loggers_to_root() -> None:
    logging.getLogger("uvicorn.access").addHandler(logging.NullHandler())

    configure_logging("DEBUG")

    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        assert logging.getLogger(name).handlers == []
        assert logging.getLogger(name).propagate is True
    assert logging.getLogger("httpx").level == logging.WARNING
