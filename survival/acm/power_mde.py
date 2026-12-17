"""Schoenfeld / Hsieh–Lavori minimum detectable HR helpers for ACM survival.

Descriptive MDE only — not post-hoc power from a fitted HR, not a go/no-go gate.
Same formulas as survival/cv/power_mde.py; event counts are ACM deaths here.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

# Default grids (ACM policy: include /7 for seven ACC families)
DEFAULT_R2_GRID = [0.0, 0.10, 0.20, 0.30, 0.40]
DEFAULT_ALPHA_SPECS = [
    (0.05, "alpha=0.05"),
    (0.05 / 7, "alpha=0.05/7"),
]
DEFAULT_POWER_SPECS = [0.80, 0.90]
DEFAULT_KS_EPV = [1, 4, 5, 13]  # ACC-only; small+ACC; small clinical; full-ish


def detectable_hr(
    n_events: float,
    r2: float = 0.0,
    alpha: float = 0.05,
    power: float = 0.80,
    sigma: float = 1.0,
) -> float:
    """Minimum detectable HR per 1 SD (two-sided Wald) given events and collinearity R²."""
    if n_events <= 0 or not np.isfinite(n_events) or r2 >= 1:
        return float("nan")
    za = norm.ppf(1 - alpha / 2)
    zb = norm.ppf(power)
    lnhr = (za + zb) / (sigma * np.sqrt(n_events * (1 - r2)))
    return float(np.exp(lnhr))


def ols_r2(y: np.ndarray | pd.Series, X: np.ndarray | pd.DataFrame) -> float:
    """Ordinary R² from OLS of y on columns of X (with intercept)."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    mask = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = y[mask], X[mask]
    if y.size < X.shape[1] + 2:
        return float("nan")
    Xd = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    ss_res = np.sum((y - Xd @ beta) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def covar_complete_case_summary(
    frame: pd.DataFrame,
    event_col: str,
    duration_col: str,
    covar_sets: dict[str, Sequence[str]],
) -> pd.DataFrame:
    """n / D / EPV under complete-case for each covariate list."""
    D_full = int(frame[event_col].sum())
    n_full = len(frame)
    eligible = frame[event_col].notna() & (frame[duration_col] > 0)
    rows = []
    for set_name, covars in covar_sets.items():
        present = [c for c in covars if c in frame.columns]
        k = len(present)
        if present:
            cc = frame.loc[eligible, list(present) + [event_col]].dropna()
            n_cc = len(cc)
            D_cc = int(cc[event_col].sum())
        else:
            n_cc, D_cc = float("nan"), float("nan")
        rows.append(
            {
                "covar_set": set_name,
                "k": k,
                "n_full": n_full,
                "D_full": D_full,
                "n_cc": n_cc,
                "D_cc": D_cc,
                "rows_dropped": (n_full - n_cc) if np.isfinite(n_cc) else np.nan,
                "events_dropped": (D_full - D_cc) if np.isfinite(D_cc) else np.nan,
                "EPV_cc_clinical_plus_ACC": (
                    D_cc / (k + 1) if np.isfinite(D_cc) and (k + 1) else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def mde_grid_table(
    D: float,
    *,
    covar_set: str = "(analysis sample)",
    events_label: str = "D_full",
    r2_grid: Iterable[float] = DEFAULT_R2_GRID,
    alpha_specs: Sequence[tuple[float, str]] = DEFAULT_ALPHA_SPECS,
    power_specs: Sequence[float] = DEFAULT_POWER_SPECS,
) -> pd.DataFrame:
    """Wide MDE table over alpha × power × R²."""
    r2_grid = list(r2_grid)
    rows = []
    for alpha, a_lab in alpha_specs:
        for power in power_specs:
            row = {
                "covar_set": covar_set,
                "events": events_label,
                "D": D,
                "alpha": a_lab,
                "power": power,
            }
            for r2 in r2_grid:
                row[f"R2={r2:.2f}"] = detectable_hr(D, r2=r2, alpha=alpha, power=power)
            rows.append(row)
    return pd.DataFrame(rows)


def build_mde_grids(
    frame: pd.DataFrame,
    event_col: str,
    duration_col: str,
    covar_sets: dict[str, Sequence[str]],
    *,
    r2_grid: Iterable[float] = DEFAULT_R2_GRID,
    alpha_specs: Sequence[tuple[float, str]] = DEFAULT_ALPHA_SPECS,
    power_specs: Sequence[float] = DEFAULT_POWER_SPECS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analysis-sample MDE grid plus complete-case grids when D_cc != D_full."""
    D_full = int(frame[event_col].sum())
    parts = [
        mde_grid_table(
            D_full,
            covar_set="(analysis sample)",
            events_label="D_full",
            r2_grid=r2_grid,
            alpha_specs=alpha_specs,
            power_specs=power_specs,
        )
    ]
    summary = covar_complete_case_summary(frame, event_col, duration_col, covar_sets)
    eligible = frame[event_col].notna() & (frame[duration_col] > 0)
    for set_name, covars in covar_sets.items():
        present = [c for c in covars if c in frame.columns]
        if not present:
            continue
        cc = frame.loc[eligible, list(present) + [event_col]].dropna()
        D_cc = int(cc[event_col].sum())
        if D_cc != D_full:
            parts.append(
                mde_grid_table(
                    D_cc,
                    covar_set=set_name,
                    events_label="D_complete_case",
                    r2_grid=r2_grid,
                    alpha_specs=alpha_specs,
                    power_specs=power_specs,
                )
            )
    return pd.concat(parts, ignore_index=True), summary


def empirical_r2_and_mde(
    frame: pd.DataFrame,
    event_col: str,
    duration_col: str,
    predictors: Sequence[str],
    covar_sets: dict[str, Sequence[str]],
    *,
    alpha: float = 0.05,
    power: float = 0.80,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Empirical ACC ~ covariates R² and MDE at that R² (80% / alpha default)."""
    D_full = int(frame[event_col].sum())
    eligible = frame[event_col].notna() & (frame[duration_col] > 0)
    r2_rows: list[dict] = []
    mde_rows: list[dict] = []
    for set_name, covars in covar_sets.items():
        present = [c for c in covars if c in frame.columns]
        k = len(present)
        if present:
            cc = frame.loc[eligible, list(present) + [event_col]].dropna()
            D_cc = int(cc[event_col].sum())
        else:
            D_cc = D_full
        d_use = D_cc if present else D_full
        for var in predictors:
            if var not in frame.columns or not present:
                continue
            work = frame[[var] + list(present)].dropna()
            r2_hat = ols_r2(work[var], work[present])
            r2_rows.append(
                {
                    "predictor": var,
                    "covar_set": set_name,
                    "k": k,
                    "n_for_R2": len(work),
                    "empirical_R2": r2_hat,
                }
            )
            hr_hat = detectable_hr(d_use, r2=r2_hat, alpha=alpha, power=power)
            mde_rows.append(
                {
                    "predictor": var,
                    "covar_set": set_name,
                    "k": k,
                    "D_used": d_use,
                    "empirical_R2": r2_hat,
                    "alpha": alpha,
                    "power": power,
                    "MDE_HR": hr_hat,
                    "MDE_protective": (
                        (1.0 / hr_hat) if np.isfinite(hr_hat) and hr_hat else np.nan
                    ),
                }
            )
    return pd.DataFrame(r2_rows), pd.DataFrame(mde_rows)


def epv_by_k_table(
    D_full: float,
    summary: pd.DataFrame,
    ks: Sequence[int] = DEFAULT_KS_EPV,
) -> pd.DataFrame:
    """EPV under D_full and each set's complete-case D for selected k values."""
    rows = []
    for _, s in summary.iterrows():
        D_cc = s["D_cc"]
        for kk in ks:
            rows.append(
                {
                    "covar_set": s["covar_set"],
                    "k_covariates": kk,
                    "EPV_D_full": D_full / kk,
                    "EPV_D_complete_case": D_cc / kk if np.isfinite(D_cc) else np.nan,
                }
            )
    return pd.DataFrame(rows)
