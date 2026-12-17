"""5-year cardiovascular mortality outcome coding.

Recomputes outcomes from raw NHANES linked-mortality fields. Does not trust
precomputed COD flags in mortality_df.csv (those are out of sync with prep logic).

Locked policy (grilling):
- CV event = ucod_leading in {1, 5} (heart disease or cerebrovascular / stroke)
- Harper 5-year clock: time = min(permth_exm, 60); drop alive with FU <= 60
- status_cr: 0 = admin censor (FU > 60), 1 = CV death <= 60, 2 = non-CV death <= 60
- event_cs: 1 iff status_cr == 1 (cause-specific); non-CV and admin are censored
- Drop deaths with missing/unusable ucod_leading; report counts in audit
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# NCHS ucod_leading codes treated as cardiovascular mortality
UCOD_HEART_DISEASE = 1
UCOD_CEREBROVASCULAR = 5
UCOD_CV = frozenset({UCOD_HEART_DISEASE, UCOD_CEREBROVASCULAR})


def code_acm_five_year(mortality: pd.DataFrame) -> pd.DataFrame:
    """Harper-style 5-year all-cause mortality (ACM cross-check)."""
    out = mortality.copy()
    out["five_year_mortality"] = np.select(
        [
            (out["mortstat"] == 1) & (out["permth_exm"] <= 60),
            out["permth_exm"] > 60,
        ],
        [1, 0],
        default=np.nan,
    )
    out["followup_60"] = np.minimum(out["permth_exm"], 60)
    return out


def code_cv_outcomes(mortality: pd.DataFrame) -> pd.DataFrame:
    """Add followup_60, status_cr, event_cs, and ACM five_year_mortality.

    Rows that must be dropped from the CV analysis sample have status_cr / event_cs
    as NaN (Harper incomplete survivors; 5-year deaths with missing COD).
    """
    required = {"SEQN", "mortstat", "permth_exm", "ucod_leading"}
    missing = required - set(mortality.columns)
    if missing:
        raise ValueError(f"mortality frame missing columns: {sorted(missing)}")

    out = code_acm_five_year(mortality)

    admin = out["permth_exm"] > 60
    death_5y = (out["mortstat"] == 1) & (out["permth_exm"] <= 60)
    cod_ok = out["ucod_leading"].notna()
    is_cv = death_5y & cod_ok & out["ucod_leading"].isin(UCOD_CV)
    is_non_cv = death_5y & cod_ok & ~out["ucod_leading"].isin(UCOD_CV)
    missing_cod = death_5y & ~cod_ok
    harper_drop = (out["mortstat"] != 1) & (out["permth_exm"] <= 60)

    status = np.full(len(out), np.nan, dtype=float)
    status[admin.to_numpy()] = 0.0
    status[is_cv.to_numpy()] = 1.0
    status[is_non_cv.to_numpy()] = 2.0
    # missing_cod and harper_drop remain NaN

    out["status_cr"] = status
    out["event_cs"] = np.where(
        np.isnan(status),
        np.nan,
        (status == 1.0).astype(float),
    )
    out["drop_missing_cod"] = missing_cod
    out["drop_harper_short_fu"] = harper_drop
    return out


def outcome_audit(coded: pd.DataFrame) -> dict[str, Any]:
    """Counts for exclusion and 3-state composition (full coded frame)."""
    n = len(coded)
    n_harper = int(coded["drop_harper_short_fu"].sum())
    n_missing_cod = int(coded["drop_missing_cod"].sum())
    eligible = coded["status_cr"].notna() & (coded["followup_60"] > 0)
    sub = coded.loc[eligible]
    cv_eligible = sub["status_cr"] == 1
    status_counts = (
        sub["status_cr"]
        .value_counts(dropna=False)
        .rename({0.0: "admin_censor", 1.0: "cv_death", 2.0: "non_cv_death"})
        .to_dict()
    )
    audit = {
        "n_input": n,
        "n_harper_short_fu_dropped": n_harper,
        "n_missing_cod_dropped": n_missing_cod,
        "n_analysis_eligible": int(eligible.sum()),
        "n_cv_death": int(cv_eligible.sum()),
        "n_cv_heart": int(
            (cv_eligible & (sub["ucod_leading"] == UCOD_HEART_DISEASE)).sum()
        ),
        "n_cv_cerebrovascular": int(
            (cv_eligible & (sub["ucod_leading"] == UCOD_CEREBROVASCULAR)).sum()
        ),
        "n_non_cv_death": int((sub["status_cr"] == 2).sum()),
        "n_admin_censor": int((sub["status_cr"] == 0).sum()),
        "status_cr_counts": status_counts,
    }
    if "five_year_mortality" in coded.columns:
        acm_events = coded.loc[eligible, "five_year_mortality"] == 1
        cv_events = coded.loc[eligible, "status_cr"] == 1
        audit["n_acm_death_in_eligible"] = int(acm_events.sum())
        audit["cv_subset_of_acm"] = bool(
            cv_events.sum() == 0
            or (cv_events & acm_events).sum() == cv_events.sum()
        )
    return audit


def filter_analysis_sample(coded: pd.DataFrame) -> pd.DataFrame:
    """Keep rows with defined CV status and positive follow-up time."""
    return coded.loc[
        coded["status_cr"].notna() & (coded["followup_60"] > 0)
    ].copy()


def cv_outcome_columns(coded: pd.DataFrame) -> pd.DataFrame:
    """Slim SEQN-level outcome table for merges."""
    cols = [
        "SEQN",
        "followup_60",
        "status_cr",
        "event_cs",
        "five_year_mortality",
        "permth_exm",
        "mortstat",
        "ucod_leading",
        "drop_missing_cod",
        "drop_harper_short_fu",
    ]
    present = [c for c in cols if c in coded.columns]
    return coded[present].copy()
