"""List, time-align, and load NHANES GT3X+ hourly CSVs without parsing sample timestamps."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

FS = 80
SAMPLES_PER_DAY = FS * 24 * 3600
FILE_START_RE = re.compile(r"(20\d{2}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")


def parse_file_start(path: str | Path) -> datetime:
    match = FILE_START_RE.search(Path(path).name)
    if match is None:
        raise ValueError(f"No dummy timestamp in filename: {path}")
    return datetime.strptime(match.group(1), "%Y-%m-%d-%H-%M-%S")


def list_hourly_files(acc_dir: str | Path, seqn: int) -> pd.DataFrame:
    folder = Path(acc_dir) / str(int(seqn))
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    rows = []
    for path in folder.glob("GT3XPLUS*.sensor.csv"):
        start = parse_file_start(path)
        rows.append({"path": str(path), "start": start, "calendar_date": start.date()})
    if not rows:
        raise FileNotFoundError(f"No GT3XPLUS sensor CSVs in {folder}")
    files = pd.DataFrame(rows).sort_values("start").reset_index(drop=True)
    first_date = files["calendar_date"].min()
    files["PAXDAY"] = files["calendar_date"].map(lambda d: (d - first_date).days + 1)
    return files


def load_xyz(path: str | Path) -> np.ndarray:
    table = pacsv.read_csv(
        str(path),
        convert_options=pacsv.ConvertOptions(
            include_columns=["X", "Y", "Z"],
            column_types={"X": pa.float32(), "Y": pa.float32(), "Z": pa.float32()},
        ),
    )
    return np.column_stack(
        [
            table["X"].to_numpy(),
            table["Y"].to_numpy(),
            table["Z"].to_numpy(),
        ]
    )


def assemble_calendar_day(day_files: pd.DataFrame, calendar_date) -> np.ndarray:
    """Place hourly files onto a midnight-aligned 24 h grid (NaN where missing)."""
    midnight = datetime.combine(calendar_date, datetime.min.time())
    xyz = np.full((SAMPLES_PER_DAY, 3), np.nan, dtype=np.float32)
    for rec in day_files.itertuples(index=False):
        data = load_xyz(rec.path)
        offset = int(round((rec.start - midnight).total_seconds() * FS))
        if offset >= SAMPLES_PER_DAY or offset + len(data) <= 0:
            continue
        start = max(0, offset)
        end = min(SAMPLES_PER_DAY, offset + len(data))
        src_start = start - offset
        src_end = src_start + (end - start)
        xyz[start:end] = data[src_start:src_end]
    return xyz
