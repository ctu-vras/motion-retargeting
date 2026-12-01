"""Centralized colored logging configuration for the pipeline."""

from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
import io
import logging
import os
import sys
from pathlib import Path
from typing import Iterable, Iterator, Optional, TypeVar

from tqdm import tqdm

_T = TypeVar("_T")


class _AnsiColorFormatter(logging.Formatter):
    """Fallback colored formatter when `rich` is unavailable."""

    COLORS = {
        logging.DEBUG: "\033[36m",     # cyan
        logging.INFO: "\033[32m",      # green
        logging.WARNING: "\033[33m",   # yellow
        logging.ERROR: "\033[31m",     # red
        logging.CRITICAL: "\033[1;31m",
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelno, "")
        orig_levelname = record.levelname
        if color:
            record.levelname = f"{color}{orig_levelname:<7}{self.RESET}"
        try:
            return super().format(record)
        finally:
            record.levelname = orig_levelname


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str | Path] = None,
) -> None:
    """Configure root logger with colored console output and optional file logging."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    handlers: list[logging.Handler] = []
    in_pycharm = os.environ.get("PYCHARM_HOSTED") == "1"
    try:
        from rich.console import Console
        from rich.logging import RichHandler

        console = (
            Console(force_terminal=True, color_system="standard", legacy_windows=False)
            if in_pycharm
            else Console()
        )
        console_handler: logging.Handler = RichHandler(
            level=numeric_level,
            console=console,
            rich_tracebacks=True,
            show_path=False,
            log_time_format="[%H:%M:%S]",
        )
        console_handler.setFormatter(logging.Formatter("%(name)s | %(message)s"))
    except ImportError:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(
            _AnsiColorFormatter(
                fmt="[%(asctime)s] %(levelname)s %(name)s | %(message)s",
                datefmt="%H:%M:%S",
            )
        )
    handlers.append(console_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(
            logging.FormatSter(
                fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        handlers.append(file_handler)

    logging.basicConfig(
        level=numeric_level,
        handlers=handlers,
        force=True,
    )

    for noisy in ("trimesh", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def progress_iter(
    iterable: Iterable[_T],
    desc: str,
    unit: str = "it",
    total: Optional[int] = None,
    colour: str = "cyan",
) -> Iterable[_T]:
    """Wrap an iterable with a consistently styled progress bar on stdout."""
    use_color = sys.stdout.isatty() or os.environ.get("PYCHARM_HOSTED") == "1"
    return tqdm(
        iterable,
        desc=desc,
        unit=unit,
        total=total,
        file=sys.stdout,
        colour=colour if use_color else None,
        dynamic_ncols=True,
    )


@contextmanager
def redirect_stdout_to_logger(
    target_logger: logging.Logger,
    level: int = logging.DEBUG,
) -> Iterator[None]:
    """Capture third-party stdout `print()` calls and forward lines to `target_logger`."""
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            yield
    finally:
        for line in buf.getvalue().splitlines():
            stripped = line.strip()
            if stripped:
                target_logger.log(level, "%s", stripped)
