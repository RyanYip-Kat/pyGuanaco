"""Logging utilities for pyArch.

Mirrors ArchR's LoggerUtils.R — provides structured logging, timing,
and log-file management for long-running analysis pipelines.
"""

from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


# ---- Log file management ----

def create_log_file(name: str = "ArchR", log_dir: str | None = None) -> str:
    """Create a timestamped log file and return its path.

    Mirrors ArchR's `createLogFile()`.

    Parameters
    ----------
    name : str
        Prefix for the log file name.
    log_dir : str or None
        Directory for the log file. If None, logs go to stdout only.

    Returns
    -------
    str
        Path to the created log file, or ":memory:" for in-memory logging.
    """
    if log_dir is None:
        return ":memory:"

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_path = log_dir / f"{name}-{timestamp}.log"
    return str(log_path)


# ---- Console logger ----

_console_logger: logging.Logger | None = None


def _get_console_logger() -> logging.Logger:
    global _console_logger
    if _console_logger is None:
        _console_logger = logging.getLogger("pyarch")
        _console_logger.setLevel(logging.DEBUG)
        if not _console_logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(logging.Formatter(
                "%(asctime)s | %(levelname)-7s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            ))
            _console_logger.addHandler(handler)
    return _console_logger


# ---- Timing utilities ----

class _Timer:
    """Simple timer for tracking elapsed time between operations."""

    def __init__(self) -> None:
        self._start = time.time()
        self._checkpoints: list[tuple[str, float]] = []

    def elapsed(self) -> float:
        return time.time() - self._start

    def checkpoint(self, label: str) -> float:
        elapsed = self.elapsed()
        self._checkpoints.append((label, elapsed))
        return elapsed

    def since_last(self) -> float:
        if not self._checkpoints:
            return self.elapsed()
        return self.elapsed() - self._checkpoints[-1][1]

    def summary(self) -> str:
        lines = [f"  {label:40s}  {elapsed:8.2f}s" for label, elapsed in self._checkpoints]
        return "\n".join(lines)


def start_timer() -> _Timer:
    """Create and return a new timer.

    Mirrors ArchR's `tstart <- Sys.time()` pattern.
    """
    return _Timer()


def log_elapsed(
    message: str,
    timer: _Timer,
    *,
    add_header: bool = False,
    verbose: bool = True,
    logger: logging.Logger | None = None,
) -> None:
    """Log a message with elapsed time since the timer started.

    Mirrors ArchR's `.logDiffTime()`.

    Parameters
    ----------
    message : str
        Message to log.
    timer : _Timer
        Timer tracking overall start time.
    add_header : bool
        If True, prefix with a header separator.
    verbose : bool
        If False, suppress output.
    logger : Logger or None
        Logger to write to (defaults to console).
    """
    if not verbose:
        return

    elapsed = timer.elapsed()
    sep = "\\n" if add_header else ""
    msg = f"{sep}{message} ({elapsed:.1f}s elapsed)"
    _log_message(msg, logger=logger)
    timer.checkpoint(message)


def _log_message(
    msg: str,
    level: str = "info",
    logger: logging.Logger | None = None,
) -> None:
    """Write a message to the logger."""
    if logger is None:
        logger = _get_console_logger()

    if level == "debug":
        logger.debug(msg)
    elif level == "warning":
        logger.warning(msg)
    elif level == "error":
        logger.error(msg)
    else:
        logger.info(msg)


# ---- Progress bar wrapper ----

def progress_bar(
    iterable: Any,
    desc: str = "",
    total: int | None = None,
    disable: bool = False,
) -> Any:
    """Create a tqdm progress bar if available, else return iterable."""
    try:
        from tqdm import tqdm
        return tqdm(iterable, desc=desc, total=total, disable=disable)
    except ImportError:
        return iterable


# ---- Context manager for section logging ----

@contextmanager
def log_section(name: str, timer: _Timer | None = None, verbose: bool = True):
    """Context manager that logs the start and end of a processing section.

    Usage
    -----
    >>> with log_section("QC Analysis", timer=start_timer()):
    ...     run_qc()
    """
    if verbose:
        _log_message(f"--- Starting: {name} ---")
    t0 = time.time()
    try:
        yield
    finally:
        elapsed = time.time() - t0
        if verbose:
            total = ""
            if timer is not None:
                total = f" (total: {timer.elapsed():.1f}s)"
            _log_message(f"--- Finished: {name} in {elapsed:.1f}s{total} ---")
