"""NHANES day tables and minute-level wear / QC flags."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from acc_io import FS, SAMPLES_PER_DAY

MIN_COLS = [f"min_{i:04d}" for i in range(1, 1441)]
SAMPLES_PER_MIN = FS * 60
PAXDAY_KEEP = (2, 8)
WAKE_WEAR_MIN = 600


def _decode_sas(series: pd.Series) -> pd.Series:
    if series.dtype == object:
        series = series.map(lambda x: x.decode() if isinstance(x, (bytes, bytearray)) else x)
    return pd.to_numeric(series, errors="coerce")


def load_paxday(paxday_dir: str | Path, seqns: list[int]) -> pd.DataFrame:
    paxday_dir = Path(paxday_dir)
    frames = []
    for name in ("PAXDAY_G.XPT", "PAXDAY_H.XPT"):
        path = paxday_dir / name
        if not path.exists():
            path = paxday_dir / name.lower()
        frames.append(pd.read_sas(path, format="xport"))
    paxday = pd.concat(frames, ignore_index=True)
    paxday["SEQN"] = _decode_sas(paxday["SEQN"]).astype("Int64")
    paxday["PAXDAYD"] = _decode_sas(paxday["PAXDAYD"]).astype("Int64")
    for col in ("PAXWWMD", "PAXSWMD", "PAXNWMD"):
        if col in paxday.columns:
            paxday[col] = _decode_sas(paxday[col])
    seqn_set = {int(s) for s in seqns}
    paxday = paxday.loc[paxday["SEQN"].isin(seqn_set)].copy()
    paxday = paxday.loc[paxday["PAXDAYD"].between(*PAXDAY_KEEP)].copy()
    paxday["ten_hours_wakewear"] = (paxday["PAXWWMD"] >= WAKE_WEAR_MIN).astype(int)
    return paxday.reset_index(drop=True)


def load_minute_flags(step_dir: str | Path, seqns: list[int]) -> dict[tuple[int, int], dict[str, np.ndarray]]:
    step_dir = Path(step_dir)
    keys = ["SEQN", "PAXDAYM"]
    usecols = keys + MIN_COLS
    seqn_set = {int(s) for s in seqns}

    pred = pd.read_csv(step_dir / "nhanes_1440_PAXPREDM.csv", usecols=usecols)
    flags = pd.read_csv(step_dir / "nhanes_1440_PAXFLGSM.csv", usecols=usecols)
    pred["SEQN"] = pred["SEQN"].astype(int)
    flags["SEQN"] = flags["SEQN"].astype(int)
    pred["PAXDAYM"] = pd.to_numeric(pred["PAXDAYM"], errors="coerce")
    flags["PAXDAYM"] = pd.to_numeric(flags["PAXDAYM"], errors="coerce")
    pred = pred.loc[pred["SEQN"].isin(seqn_set) & pred["PAXDAYM"].between(*PAXDAY_KEEP)]
    flags = flags.loc[flags["SEQN"].isin(seqn_set) & flags["PAXDAYM"].between(*PAXDAY_KEEP)]

    merged = pred.merge(flags, on=keys, how="outer", suffixes=("_pred", "_flg"))
    out: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    pred_cols = [f"{c}_pred" for c in MIN_COLS]
    flg_cols = [f"{c}_flg" for c in MIN_COLS]

    pred_mat = merged[pred_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    flg_mat = merged[flg_cols].to_numpy()
    seqns = merged["SEQN"].astype(int).to_numpy()
    days = merged["PAXDAYM"].astype(int).to_numpy()

    def _is_qc_value(v) -> bool:
        if v is True:
            return True
        if v is False or v is None:
            return False
        if isinstance(v, (float, np.floating)) and np.isnan(v):
            return False
        if isinstance(v, (int, float, np.integer, np.floating)):
            return int(v) == 1
        s = str(v).strip().lower()
        if s in {"", "nan", "none", "false", "0", "f"}:
            return False
        return s in {"true", "1", "t"}

    for i in range(len(merged)):
        flag_row = flg_mat[i]
        is_qc = np.fromiter((_is_qc_value(v) for v in flag_row), dtype=bool, count=len(flag_row))
        out[(int(seqns[i]), int(days[i]))] = {
            "pred": np.nan_to_num(pred_mat[i], nan=-1).astype(np.int16),
            "qc": is_qc,
        }
    return out


def expand_minute_mask(
    pred: np.ndarray,
    qc: np.ndarray,
    mode: str = "primary",
    n_samples: int = SAMPLES_PER_DAY,
) -> np.ndarray:
    """True = keep sample. primary: wake/sleep, no QC. include_nonwear: also keep PAXPREDM=3."""
    if mode == "primary":
        keep_min = np.isin(pred, (1, 2)) & ~qc
    elif mode == "include_nonwear":
        keep_min = np.isin(pred, (1, 2, 3)) & ~qc
    else:
        raise ValueError(f"Unknown wear mask mode: {mode}")
    keep = np.repeat(keep_min.astype(bool), SAMPLES_PER_MIN)
    if len(keep) < n_samples:
        keep = np.pad(keep, (0, n_samples - len(keep)), constant_values=False)
    return keep[:n_samples]


def wake_minute_mask(pred: np.ndarray, qc: np.ndarray) -> np.ndarray:
    return np.isin(pred, (1,)) & ~qc


def save_wear_cache(path: str | Path, minute_flags: dict, paxday: pd.DataFrame) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump({"minutes": minute_flags, "paxday": paxday}, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_wear_cache(path: str | Path) -> dict:
    with Path(path).open("rb") as f:
        return pickle.load(f)
