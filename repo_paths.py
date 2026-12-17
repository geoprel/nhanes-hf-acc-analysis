"""Repository path constants for NHANES accelerometry analyses."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

DATA_DIR = REPO_ROOT / "data"
FEATURE_METADATA = REPO_ROOT / "feature_extraction" / "metadata"
FEATURE_PHYSIONET = REPO_ROOT / "feature_extraction" / "timeseries_features"
PHYSIONET_DATA = REPO_ROOT / "feature_extraction" / "physionet-data"
FEATURE_RAW_ACC_OUTPUT = REPO_ROOT / "feature_extraction" / "raw_acc_features" / "output"
RELIABILITY_DATA = REPO_ROOT / "feature_extraction" / "reliability" / "data"
SURVIVAL_ACM = REPO_ROOT / "survival" / "acm"
SURVIVAL_CV = REPO_ROOT / "survival" / "cv"

_RAW_ACC_ENV = "NHANES_RAW_ACC_DIR"
_default_raw_acc = REPO_ROOT / "external" / "nhanes_acc"
_env_raw = os.environ.get(_RAW_ACC_ENV, "").strip()
RAW_ACC_DIR = Path(_env_raw) if _env_raw else _default_raw_acc


def require_raw_acc_dir() -> Path:
    """Return RAW_ACC_DIR or raise with setup instructions."""
    if not RAW_ACC_DIR.is_dir():
        raise FileNotFoundError(
            f"Raw 80 Hz ACC directory not found: {RAW_ACC_DIR}\n"
            f"Set environment variable {_RAW_ACC_ENV} to your extracted CDC FTP data, or place "
            f"files under {_default_raw_acc} (see README)."
        )
    return RAW_ACC_DIR


def ensure_repo_on_sys_path() -> None:
    """Allow `import repo_paths` from notebooks in subdirectories."""
    import sys

    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)