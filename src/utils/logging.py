"""Structured logging with market tags."""

from __future__ import annotations

import logging
import sys

import structlog


def setup_logging(level: str = "INFO", market: str | None = None) -> None:
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, level.upper(), logging.INFO),
    )
    processors: list = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
    ]
    if market:
        processors.insert(1, structlog.processors.CallsiteParameterAdder())
    processors.append(structlog.dev.ConsoleRenderer())
    structlog.configure(processors=processors)


def get_logger(name: str, **bind: str):
    return structlog.get_logger(name).bind(**bind)
