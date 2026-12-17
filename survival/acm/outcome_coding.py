"""5-year all-cause mortality (ACM) outcome coding.

Recomputes Harper-style outcomes from raw NHANES linked-mortality fields.
Matches the coding used in acm/survival_*.ipynb (not CV competing-risk coding).

Locked policy:
- Event = death within 60 months of exam (mortstat == 1 & permth_exm <= 60)
- Survivor / admin censor = permth_exm > 60 (follow-up censored at 60)
- Harper drop: alive with FU <= 60 → five_year_mortality = NaN (excluded)
- COD is not required for ACM; ucod_leading is optional for descriptive checks
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def code_acm_outcomes(mortality: pd.DataFrame) -> pd.DataFrame:
    """Add five_year_mortality, followup_60, and Harper drop flag."""
    required = {"SEQN", "mortstat", "permth_exm"}
    missing = required - set(mortality.columns)
    if missing:
        raise ValueError(f"mortality frame missing columns: {sorted(missing)}")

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
    out["drop_harper_short_fu"] = (out["mortstat"] != 1) & (out["permth_exm"] <= 60)
    return out


def outcome_audit(coded: pd.DataFrame) -> dict[str, Any]:
    """Counts for Harper exclusion and ACM event composition."""
    n = len(coded)
    n_harper = int(coded["drop_harper_short_fu"].sum())
    eligible = coded["five_year_mortality"].notna() & (coded["followup_60"] > 0)
    sub = coded.loc[eligible]
    n_death = int((sub["five_year_mortality"] == 1).sum())
    n_alive = int((sub["five_year_mortality"] == 0).sum())
    audit: dict[str, Any] = {
        "n_input": n,
        "n_harper_short_fu_dropped": n_harper,
        "n_analysis_eligible": int(eligible.sum()),
        "n_acm_death": n_death,
        "n_admin_censor_alive": n_alive,
    }
    if "ucod_leading" in coded.columns and n_death > 0:
        deaths = sub.loc[sub["five_year_mortality"] == 1]
        audit["n_acm_death_missing_cod"] = int(deaths["ucod_leading"].isna().sum())
        audit["ucod_leading_value_counts"] = (
            deaths["ucod_leading"].value_counts(dropna=False).to_dict()
        )
    return audit


def filter_analysis_sample(coded: pd.DataFrame) -> pd.DataFrame:
    """Keep rows with defined ACM status and positive follow-up time."""
    return coded.loc[
        coded["five_year_mortality"].notna() & (coded["followup_60"] > 0)
    ].copy()


def acm_outcome_columns(coded: pd.DataFrame) -> pd.DataFrame:
    """Slim SEQN-level outcome table for merges."""
    cols = [
        "SEQN",
        "followup_60",
        "five_year_mortality",
        "permth_exm",
        "mortstat",
        "ucod_leading",
        "drop_harper_short_fu",
    ]
    present = [c for c in cols if c in coded.columns]
    return coded[present].copy()
