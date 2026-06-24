"""Logging setup for the long-running operational scripts.

The batch jobs (download, predict, embed, crops) run unattended for hours, so their
discrete status and error lines go through logging, with timestamps and levels, to
stderr: an operator can filter warnings and errors and see when each phase started and
finished. The live progress bars stay on stdout (see progress.py), so this configures
only the status/summary/error lines, not the bars.
"""

from __future__ import annotations

import logging


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure logging with a timestamped 'time LEVEL message' format; return the package logger.

    Idempotent: basicConfig is a no-op once the root logger has a handler, so calling this
    from several entry points does not double-install. Logs to stderr (basicConfig's
    default), so the carriage-return progress lines on stdout stay clean.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("camera_trap_id")
