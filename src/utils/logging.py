"""Console logging in the same format as scripts/lib/common.sh.

Levels map to tags: DEBUG, [INFO], [OK] (custom level 25), [WARN], [FAIL].
"""
from __future__ import annotations

import logging
import os
import sys

OK_LEVEL = 25
logging.addLevelName(OK_LEVEL, "OK")

_TAGS = {
    logging.DEBUG: "[DEBUG]",
    logging.INFO: "[INFO]",
    OK_LEVEL: "[OK]  ",
    logging.WARNING: "[WARN]",
    logging.ERROR: "[FAIL]",
    logging.CRITICAL: "[FAIL]",
}


class _Formatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        ts = self.formatTime(record, "%Y-%m-%d %H:%M:%S")
        tag = _TAGS.get(record.levelno, f"[{record.levelname}]")
        return f"{ts} {tag} {record.getMessage()}"


class Logger(logging.Logger):
    def ok(self, msg: str, *args, **kwargs) -> None:
        if self.isEnabledFor(OK_LEVEL):
            self._log(OK_LEVEL, msg, args, **kwargs)


logging.setLoggerClass(Logger)


def get_logger(name: str = "slm") -> Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(_Formatter())
        logger.addHandler(h)
        logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))
        logger.propagate = False
    return logger  # type: ignore[return-value]


def banner(logger: logging.Logger, title: str) -> None:
    logger.info("-" * 60)
    logger.info(title)
    logger.info("-" * 60)
