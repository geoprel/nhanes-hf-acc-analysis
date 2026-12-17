"""One-SEQN end-to-end processing: raw ACC → window parquet + daily rows."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from acc_features import daily_from_windows
from acc_io import assemble_calendar_day, list_hourly_files
from acc_signal import (
    WINDOW_SECS,
    apply_sample_mask,
    butter_sos,
    filter_xyz,
    vector_magnitude_mg,
    window_metrics,
)
from acc_wear import PAXDAY_KEEP, expand_minute_mask, wake_minute_mask


def _windows_to_rows(
    metrics: dict[str, np.ndarray],
    window_sec: int,
    seqn: int,
    paxday: int,
    stream: str,
    wear_mask: str,
) -> list[dict]:
    n = len(metrics["svm"])
    rows = []
    for i in range(n):
        rows.append(
            {
                "SEQN": seqn,
                "PAXDAY": paxday,
                "stream": stream,
                "wear_mask": wear_mask,
                "window_sec": window_sec,
                "window_idx": i,
                "enmo": metrics["enmo"][i],
                "svm": metrics["svm"][i],
                "mad": metrics["mad"][i],
                "n_valid_samples": int(metrics["n_valid_samples"][i]),
            }
        )
    return rows


def process_day_xyz(
    xyz: np.ndarray,
    pred: np.ndarray | None,
    qc: np.ndarray | None,
    seqn: int,
    paxday: int,
    sos,
    wear_modes: tuple[str, ...] = ("primary", "include_nonwear"),
) -> tuple[list[dict], list[dict]]:
    """Return (window_rows, daily_rows) for one calendar day."""
    window_rows: list[dict] = []
    daily_rows: list[dict] = []

    # Filtered stream from unmasked axes (filter before masking so edges are clean),
    # then apply wear mask after filtering.
    xyz_filt = filter_xyz(xyz, sos=sos)

    for wear_mask in wear_modes:
        if pred is None or qc is None:
            keep = np.ones(len(xyz), dtype=bool)
            wake_min = None
        else:
            keep = expand_minute_mask(pred, qc, mode=wear_mask, n_samples=len(xyz))
            wake_min = wake_minute_mask(pred, qc)

        for stream, src in (("raw", xyz), ("filt", xyz_filt)):
            masked = apply_sample_mask(src, keep)
            vm = vector_magnitude_mg(masked)
            day_win: dict[int, pd.DataFrame] = {}
            for wsec in WINDOW_SECS:
                m = window_metrics(vm, wsec)
                rows = _windows_to_rows(m, wsec, seqn, paxday, stream, wear_mask)
                window_rows.extend(rows)
                day_win[wsec] = pd.DataFrame(rows)

            win1 = day_win[60]
            daily_rows.append(
                daily_from_windows(
                    win1,
                    day_win.get(360),
                    wake_min,
                    seqn,
                    paxday,
                    stream,
                    wear_mask,
                )
            )
    return window_rows, daily_rows


def process_seqn(
    seqn: int,
    acc_dir: str | Path,
    minute_flags: dict,
    out_dir: str | Path,
    overwrite: bool = False,
    wear_modes: tuple[str, ...] = ("primary", "include_nonwear"),
) -> dict:
    """
    Process one SEQN for PAXDAY 2–8.
    Writes output/windows/{SEQN}.parquet and returns daily DataFrame as dict summary.
    """
    seqn = int(seqn)
    out_dir = Path(out_dir)
    win_path = out_dir / "windows" / f"{seqn}.parquet"
    daily_path = out_dir / "daily" / f"{seqn}.parquet"
    win_path.parent.mkdir(parents=True, exist_ok=True)
    daily_path.parent.mkdir(parents=True, exist_ok=True)

    if win_path.exists() and daily_path.exists() and not overwrite:
        return {"SEQN": seqn, "status": "skipped", "path": str(win_path)}

    files = list_hourly_files(acc_dir, seqn)
    files = files.loc[files["PAXDAY"].between(*PAXDAY_KEEP)].copy()
    if files.empty:
        return {"SEQN": seqn, "status": "no_days", "path": None}

    sos = butter_sos()
    all_windows: list[dict] = []
    all_daily: list[dict] = []

    for paxday, day_files in files.groupby("PAXDAY", sort=True):
        paxday = int(paxday)
        calendar_date = day_files["calendar_date"].iloc[0]
        xyz = assemble_calendar_day(day_files, calendar_date)
        flags = minute_flags.get((seqn, paxday))
        if flags is None:
            pred = qc = None
        else:
            pred = flags["pred"]
            qc = flags["qc"]
        wrows, drows = process_day_xyz(
            xyz, pred, qc, seqn, paxday, sos, wear_modes=wear_modes
        )
        all_windows.extend(wrows)
        all_daily.extend(drows)

    win_df = pd.DataFrame(all_windows)
    daily_df = pd.DataFrame(all_daily)
    win_df.to_parquet(win_path, index=False)
    daily_df.to_parquet(daily_path, index=False)
    return {
        "SEQN": seqn,
        "status": "ok",
        "path": str(win_path),
        "n_window_rows": len(win_df),
        "n_daily_rows": len(daily_df),
    }


def process_seqn_worker(args: tuple) -> dict:
    """Picklable worker for ProcessPoolExecutor."""
    seqn, acc_dir, wear_cache_path, out_dir, overwrite = args
    from acc_wear import load_wear_cache

    cache = load_wear_cache(wear_cache_path)
    return process_seqn(
        seqn,
        acc_dir,
        cache["minutes"],
        out_dir,
        overwrite=overwrite,
    )
