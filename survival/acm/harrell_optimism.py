"""Harrell bootstrap optimism correction for nested Cox C-index / paired ΔC.

Delegates to ``nested_bootstrap_metrics`` (C-index only) for a single implementation.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PARENT = Path(__file__).resolve().parents[1]
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

from nested_bootstrap_metrics import nested_bootstrap_with_optimism  # noqa: E402


def nested_c_bootstrap_with_optimism(
    cox_cc,
    clinical_cols,
    predictors,
    acc_z_cols,
    fit_nested,
    duration_col,
    event_col,
    c_base_hat,
    nested_summary,
    n_boot=2000,
    seed=42,
):
    """Paired bootstrap C / ΔC plus Harrell optimism correction."""
    c_index_nested, c_index_delta, optimism_summary, _ = nested_bootstrap_with_optimism(
        cox_cc=cox_cc,
        clinical_cols=clinical_cols,
        predictors=predictors,
        acc_z_cols=acc_z_cols,
        fit_nested=fit_nested,
        duration_col=duration_col,
        event_col=event_col,
        c_base_hat=c_base_hat,
        nested_summary=nested_summary,
        n_boot=n_boot,
        seed=seed,
        idi_apparent=None,
        compute_idi_nri=False,
    )
    return c_index_nested, c_index_delta, optimism_summary