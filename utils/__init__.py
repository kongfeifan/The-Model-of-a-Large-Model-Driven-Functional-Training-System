# -*- coding: utf-8 -*-
"""
Utility Functions
==========================================
Common utilities: logging, random seeding, directory management,
and file I/O.
"""

import json
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np

# ============================ Logging Configuration ============================
_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_LOGGERS = {}


def get_logger(name: str = "osits", level: int = logging.INFO) -> logging.Logger:
    """Get a global logger (singleton) to avoid duplicate handlers."""
    if name in _LOGGERS:
        return _LOGGERS[name]
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)
    logger.propagate = False
    _LOGGERS[name] = logger
    return logger


def set_seed(seed: int = 42) -> None:
    """Fix the global random seed for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass  # torch is an optional dependency


# ============================ Directory Management ============================
def ensure_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


# ============================ File I/O ============================
def save_json(data, path: Path, indent: int = 2) -> None:
    """Save data to a JSON file."""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent, default=str)


def load_json(path: Path):
    """Load a JSON file."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_txt(text: str, path: Path) -> None:
    """Save a plain text file."""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def read_txt(path: Path) -> str:
    """Read a plain text file."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# ============================ Numeric Utilities ============================
def safe_div(a, b, default: float = 0.0) -> float:
    """Safe division; returns the default value when the divisor is zero."""
    if b == 0 or np.isclose(b, 0):
        return default
    return a / b


def clamp(value: float, low: float, high: float) -> float:
    """Clamp a value into the [low, high] range."""
    return max(low, min(high, value))
