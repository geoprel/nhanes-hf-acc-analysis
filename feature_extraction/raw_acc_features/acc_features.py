"""Daily and participant-level feature collapse from window tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from acc_signal import MVPA_MG, PERCENTILES, SED_MG


def peak_nth_highest(values: np.ndarray, n: int = 30) -> float:
    """Peak-30CAD-style daily peak: mean of the top n non-consecutive minute values.

    For each valid day, take the highest n finite minute/window values (non-contiguous
    order statistics) and average them. Returns NaN if fewer than n valid values.
    Person-level features average these daily peaks across qualifying days.

    Refs:
    - https://journals.sagepub.com/doi/10.1177/15459683231206741
    - https://www.sciencedirect.com/science/article/pii/S2211034825005632#bib0048
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < n:
        return np.nan
    return float(np.mean(np.partition(x, -n)[-n:]))


def daily_from_windows(
    win_1min: pd.DataFrame,
    win_6min: pd.DataFrame | None,
    wake_keep_min: np.ndarray | None,
    seqn: int,
    paxday: int,
    stream: str,
    wear_mask: str,
) -> dict:
    """One daily summary row from 1-min (and optionally unused 6-min) window frame."""
    enmo = win_1min["enmo"].to_numpy(dtype=float)
    svm = win_1min["svm"].to_numpy(dtype=float)
    mad = win_1min["mad"].to_numpy(dtype=float)
    n_valid_wear = int(np.isfinite(svm).sum())


    row = {
        "SEQN": seqn,
        "PAXDAY": paxday,
        "stream": stream,
        "wear_mask": wear_mask,
        "n_valid_wear_minutes": n_valid_wear,
        "mean_enmo": float(np.nanmean(enmo)) if n_valid_wear else np.nan,
        "mean_svm": float(np.nanmean(svm)) if n_valid_wear else np.nan,
        "mean_mad": float(np.nanmean(mad)) if n_valid_wear else np.nan,
        "peak_30_enmo": peak_nth_highest(enmo, 30),
        "peak_30_svm": peak_nth_highest(svm, 30),
        "peak_30_mad": peak_nth_highest(mad, 30),
    }
    return row


def person_from_daily_and_windows(
    daily: pd.DataFrame,
    windows: pd.DataFrame,
    qualifying_days: set[int],
    seqn: int,
    stream: str,
    wear_mask: str,
) -> dict:
    """Person-level row: means over ≥10 h wake days + pooled 1-min and 6-min percentiles."""
    d = daily.loc[
        (daily["SEQN"] == seqn)
        & (daily["stream"] == stream)
        & (daily["wear_mask"] == wear_mask)
        & (daily["PAXDAY"].isin(qualifying_days))
    ]
    row = {
        "SEQN": seqn,
        "stream": stream,
        "wear_mask": wear_mask,
        "n_days": int(len(d)),
        "mean_daily_enmo": float(d["mean_enmo"].mean()) if len(d) else np.nan,
        "mean_daily_svm": float(d["mean_svm"].mean()) if len(d) else np.nan,
        "mean_daily_mad": float(d["mean_mad"].mean()) if len(d) else np.nan,
        "peak_30_enmo": float(d["peak_30_enmo"].mean()) if len(d) else np.nan,
        "peak_30_svm": float(d["peak_30_svm"].mean()) if len(d) else np.nan,
        "peak_30_mad": float(d["peak_30_mad"].mean()) if len(d) else np.nan,
        "mean_sed_min": float(d["sed_min"].mean()) if len(d) else np.nan,
        "mean_lpa_min": float(d["lpa_min"].mean()) if len(d) else np.nan,
        "mean_mvpa_min": float(d["mvpa_min"].mean()) if len(d) else np.nan,
        "mean_wake_sed_min": float(d["wake_sed_min"].mean()) if len(d) else np.nan,
        "mean_wake_lpa_min": float(d["wake_lpa_min"].mean()) if len(d) else np.nan,
        "mean_wake_mvpa_min": float(d["wake_mvpa_min"].mean()) if len(d) else np.nan,
    }

    w = windows.loc[
        (windows["SEQN"] == seqn)
        & (windows["stream"] == stream)
        & (windows["wear_mask"] == wear_mask)
        & (windows["PAXDAY"].isin(qualifying_days))
    ]
    for epoch, tag in ((60, "1min"), (360, "6min")):
        sub = w.loc[w["window_sec"] == epoch]
        for metric in ("enmo", "svm", "mad"):
            x = sub[metric].to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            for p in PERCENTILES:
                key = f"{metric}_{tag}_p{p}"
                row[key] = float(np.percentile(x, p)) if x.size else np.nan
    return row


def reduce_all_seqns(
    windows: pd.DataFrame,
    daily: pd.DataFrame,
    paxday: pd.DataFrame,
) -> pd.DataFrame:
    """Build person table for all SEQN × stream × wear_mask in daily."""
    # Qualifying days: PAXWWMD >= 600
    q = paxday.loc[paxday["ten_hours_wakewear"] == 1, ["SEQN", "PAXDAYD"]].copy()
    q["SEQN"] = q["SEQN"].astype(int)
    q["PAXDAYD"] = q["PAXDAYD"].astype(int)
    qual = {(int(r.SEQN), int(r.PAXDAYD)) for r in q.itertuples(index=False)}

    rows = []
    keys = daily[["SEQN", "stream", "wear_mask"]].drop_duplicates()
    for rec in keys.itertuples(index=False):
        seqn = int(rec.SEQN)
        days = {d for (s, d) in qual if s == seqn}
        rows.append(
            person_from_daily_and_windows(
                daily, windows, days, seqn, rec.stream, rec.wear_mask
            )
        )
    return pd.DataFrame(rows)
