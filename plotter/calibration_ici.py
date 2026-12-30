"""Unpenalized Cox calibration: quintile means + SurvivalEVAL ICI/E50/E90.

Rebuilds each ACC family's frozen complete-case frame the same way as the
survival notebooks. One Cox fit per model — no nested bootstrap.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

_PLOTTER = Path(__file__).resolve().parent
_REPO = _PLOTTER.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from repo_paths import (  # noqa: E402
    FEATURE_METADATA,
    FEATURE_PHYSIONET,
    FEATURE_RAW_ACC_OUTPUT,
    SURVIVAL_ACM,
    SURVIVAL_CV,
)

T_HORIZON = 60.0

COVAR_FULL = [
    "age_screening",
    "gender_f",
    "bmi",
    "current_smoker",
    "cad_yn",
    "diabetes_sr_lab_or_med",
    "mi_yn",
    "stroke_yn",
    "cancer_yn",
    "hypertension_sr",
    "bp_meds_yn",
    "antihyperlipidemic_yn",
]
COVAR_SMALL = [
    "age_screening",
    "gender_f",
    "diabetes_sr_lab_or_med",
    "antihyperlipidemic_yn",
]
CONT_CLIN = ["age_screening", "bmi"]
BP_MED_SRC = [
    "acei_yn",
    "arb_yn",
    "cac_blocker_yn",
    "diuretic_yn",
    "beta_blocker_yn",
    "renin_inhibitor_yn",
    "arni_yn",
]
LIPID_SRC = ["statin_yn", "pcsk9i_yn"]

PHYSIONET_FAMILIES = frozenset({"ac", "mims", "rfsteps", "sslsteps"})
RAW_FAMILIES = frozenset({"enmo", "mad", "svm"})

ICI_COLS = [
    "acc_family",
    "covar_set",
    "predictor",
    "statistic_group",
    "ici",
    "e50",
    "e90",
    "emax",
    "t_horizon",
    "n",
    "n_events",
]

_acc_cache: dict[str, pd.DataFrame] = {}
_meta_cache: dict[str, pd.DataFrame] = {}
# (outcome, acc_family, covar_set, predictor) -> quintile group frame
QUINTILE_CACHE: dict[tuple[str, str, str, str], pd.DataFrame] = {}

ACC_FAMILY_DISPLAY: dict[str, str] = {
    "enmo": "ENMO",
    "svm": "SVM",
    "ac": "AC",
    "mims": "MIMS",
    "mad": "MAD",
    "rfsteps": "RF-steps",
    "sslsteps": "SSL-steps",
    "baseline": "Baseline",
}

STATISTIC_DISPLAY: dict[str, str] = {
    "mean": "Mean",
    "peak30": "P30CAD",
    "p95": "P95",
    "p99": "P99",
    "max": "Max",
    "p100": "Max",
}


def format_acc_family_display(key: str) -> str:
    k = str(key).lower()
    if k in ACC_FAMILY_DISPLAY:
        return ACC_FAMILY_DISPLAY[k]
    return k.upper()


def format_statistic_display(key: str) -> str:
    k = str(key).lower()
    return STATISTIC_DISPLAY.get(k, str(key))


def format_calibration_legend_label(
    acc_family: str,
    predictor: str,
    statistic_group: str | None,
    delta_c: float,
) -> str:
    if predictor == "baseline" or (statistic_group or "").lower() == "baseline":
        return "Baseline"
    fam = format_acc_family_display(acc_family)
    stat = statistic_group or infer_statistic_group(predictor)
    stat_disp = format_statistic_display(stat)
    return f"{fam} {stat_disp}  ΔC={float(delta_c):.3f}"


def infer_statistic_group(predictor: str) -> str:
    if predictor == "baseline":
        return "baseline"
    p = predictor.lower()
    if p.startswith("mean_daily") or p.startswith("mean_"):
        return "mean"
    if "peak_30" in p:
        return "peak30"
    if p.endswith("_p100") or p.startswith("max_") or p == "max":
        return "max"
    for pct in ("p70", "p75", "p80", "p85", "p90", "p95", "p99"):
        if p == pct or p.endswith("_" + pct):
            return pct
    return predictor


def _or_flags(df: pd.DataFrame, name: str, src: list[str]) -> pd.DataFrame:
    if name in df.columns:
        return df
    have = [c for c in src if c in df.columns]
    if not have:
        raise KeyError(f"{name} is missing and cannot be derived from {src}")
    out = df.copy()
    out[name] = out[have].eq(1).any(axis=1).astype(float)
    out.loc[out[have].isna().all(axis=1), name] = np.nan
    return out


def _enrich_demographics(dems: pd.DataFrame) -> pd.DataFrame:
    out = dems.copy()
    out["diabetes_sr_lab_or_med"] = np.where(
        out["diabetes_yn"] == 1,
        1,
        np.where(
            out["hba1c"] >= 6.5,
            1,
            np.where(
                out["fasting_glucose_mm"] >= 7,
                1,
                np.where(out["antidiabetic_yn"] == 1, 1, 0),
            ),
        ),
    )
    out["htn_sr_or_med"] = np.where(
        out["hypertension_sr"] == 1,
        1,
        np.where(out["bp_meds_yn"] == 1, 1, 0),
    )
    return out


def load_acc_features(acc_family: str) -> pd.DataFrame:
    if acc_family in PHYSIONET_FAMILIES:
        key = "physionet"
        path = FEATURE_PHYSIONET / "acc_physionet_features.csv"
    elif acc_family in RAW_FAMILIES:
        key = "raw"
        path = FEATURE_RAW_ACC_OUTPUT / "person_acc_features.csv"
    else:
        raise ValueError(f"Unknown acc_family: {acc_family}")
    if key not in _acc_cache:
        acc = pd.read_csv(path)
        # person_acc_features.csv: 4 rows/SEQN (stream × wear_mask); match survival notebooks
        if key == "raw" and {"stream", "wear_mask"}.issubset(acc.columns):
            acc = acc[
                (acc["stream"] == "raw") & (acc["wear_mask"] == "primary")
            ].copy()
        _acc_cache[key] = acc
    return _acc_cache[key]

def load_metadata() -> pd.DataFrame:
    if "dems" not in _meta_cache:
        _meta_cache["dems"] = _enrich_demographics(
            pd.read_csv(FEATURE_METADATA / "metadata.csv")
        )
        _meta_cache["mort"] = pd.read_csv(FEATURE_METADATA / "mortality_df.csv")
    return _meta_cache["dems"]


_oc_mods: dict[str, object] = {}


def _load_outcome_module(outcome: str):
    import importlib.util

    if outcome in _oc_mods:
        return _oc_mods[outcome]
    path = (SURVIVAL_ACM if outcome == "acm" else SURVIVAL_CV) / "outcome_coding.py"
    spec = importlib.util.spec_from_file_location(f"outcome_coding_{outcome}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _oc_mods[outcome] = mod
    return mod


def _outcome_table(outcome: str) -> tuple[pd.DataFrame, str, str]:
    load_metadata()
    mort = _meta_cache["mort"]
    oc = _load_outcome_module(outcome)
    if outcome == "acm":
        coded = oc.code_acm_outcomes(mort)
        slim = oc.acm_outcome_columns(coded)
        return slim, "followup_60", "five_year_mortality"
    if outcome == "cv":
        coded = oc.code_cv_outcomes(mort)
        slim = oc.cv_outcome_columns(coded)
        return slim, "followup_60", "event_cs"
    raise ValueError(f"outcome must be 'acm' or 'cv', got {outcome!r}")


def results_dir_for(outcome: str) -> Path:
    if outcome == "acm":
        return SURVIVAL_ACM / "results"
    if outcome == "cv":
        return SURVIVAL_CV / "results"
    raise ValueError(outcome)


def clinical_cols_for(covar_set: str) -> tuple[list[str], list[str]]:
    if covar_set == "full":
        raw = list(COVAR_FULL)
    elif covar_set == "small":
        raw = list(COVAR_SMALL)
    else:
        raise ValueError(covar_set)
    clin = [f"z_{c}" if c in CONT_CLIN else c for c in raw]
    return raw, clin


def build_cox_cc(
    outcome: str,
    acc_family: str,
    covar_set: str,
    predictors: list[str],
) -> tuple[pd.DataFrame, list[str], str, str]:
    """Frozen complete-case frame + clinical model columns."""
    acc = load_acc_features(acc_family)
    dems = load_metadata()
    outcomes, duration_col, event_col = _outcome_table(outcome)
    covar_raw, clinical_cols = clinical_cols_for(covar_set)

    work = acc.merge(dems, on="SEQN", how="inner")
    work = work.merge(outcomes, on="SEQN", how="inner")
    work = work.loc[work[event_col].notna() & (work[duration_col] > 0)].copy()
    work[event_col] = work[event_col].astype(int)
    if "mi_yn" in work.columns and "cad_yn" in work.columns:
        work.loc[work["mi_yn"] == 1, "cad_yn"] = 1

    if "bp_meds_yn" in covar_raw:
        work = _or_flags(work, "bp_meds_yn", BP_MED_SRC)
    for lipid_name in ("antihyperlipidemic_yn", "lipid_lowering_agents_yn"):
        if lipid_name in covar_raw:
            work = _or_flags(work, lipid_name, LIPID_SRC)

    missing = [c for c in covar_raw + predictors if c not in work.columns]
    if missing:
        raise KeyError(f"missing columns for {acc_family}/{covar_set}: {missing}")

    need = covar_raw + predictors + [duration_col, event_col, "SEQN"]
    cox_cc = work[need].dropna().copy()
    z_src = [c for c in CONT_CLIN if c in covar_raw] + list(predictors)
    for c in z_src:
        cox_cc[f"z_{c}"] = (cox_cc[c] - cox_cc[c].mean()) / cox_cc[c].std(ddof=1)
    return cox_cc, clinical_cols, duration_col, event_col


def fit_unpen(df: pd.DataFrame, model_cols, duration_col: str, event_col: str) -> CoxPHFitter:
    use = df[list(model_cols) + [duration_col, event_col]]
    cph = CoxPHFitter()
    cph.fit(use, duration_col=duration_col, event_col=event_col)
    return cph


def pred_5y_risk(cph: CoxPHFitter, df: pd.DataFrame, t: float = T_HORIZON) -> np.ndarray:
    surv = cph.predict_survival_function(df, times=[t])
    return 1.0 - surv.iloc[0].to_numpy(dtype=float)


def quintile_points(p: np.ndarray, event: np.ndarray, n_groups: int = 5) -> pd.DataFrame:
    p = np.asarray(p, dtype=float)
    event = np.asarray(event, dtype=float)
    groups = pd.qcut(p, q=n_groups, labels=False, duplicates="drop")
    rows = []
    for g in sorted(pd.unique(groups)):
        mask = groups == g
        rows.append(
            {
                "group": int(g) + 1,
                "n": int(mask.sum()),
                "p_mean": float(p[mask].mean()),
                "o_mean": float(event[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def _parse_ici_result(result) -> dict[str, float]:
    """Normalize SurvivalEVAL ICI return value to ici/e50/e90/emax."""
    keys = ("ici", "e50", "e90", "emax")
    if isinstance(result, dict):
        lower = {str(k).lower().replace("_", ""): v for k, v in result.items()}
        aliases = {
            "ici": ("ici",),
            "e50": ("e50",),
            "e90": ("e90",),
            "emax": ("emax", "e_max"),
        }
        out = {}
        for name, cands in aliases.items():
            val = float("nan")
            for cand in cands:
                compact = cand.lower().replace("_", "")
                if compact in lower:
                    arr = np.asarray(lower[compact], dtype=float).reshape(-1)
                    if arr.size:
                        val = float(arr[0])
                    break
            out[name] = val
        return out
    if isinstance(result, (tuple, list)):
        vals = [float(x) for x in result[:4]]
        while len(vals) < 4:
            vals.append(float("nan"))
        return dict(zip(keys, vals))
    raise TypeError(f"Unexpected ICI result type: {type(result)!r}")


def ici_e50_e90(
    cph: CoxPHFitter,
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    t: float = T_HORIZON,
) -> dict[str, float]:
    from SurvivalEVAL import LifelinesEvaluator

    surv = cph.predict_survival_function(df)
    times = df[duration_col].to_numpy(dtype=float)
    events = df[event_col].to_numpy(dtype=float)
    evl = LifelinesEvaluator(surv, times, events, times, events)
    result = evl.integrated_calibration_index(target_time=t, draw_figure=False)
    if isinstance(result, tuple):
        result = result[0]
    parsed = _parse_ici_result(result)
    parsed["t_horizon"] = float(t)
    return parsed


def upsert_ici(frame: pd.DataFrame, outcome: str) -> Path:
    path = results_dir_for(outcome) / "ici.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = frame.copy()
    keys = ["acc_family", "covar_set"]
    if path.exists():
        old = pd.read_csv(path)
        old_keys = old[keys].astype(str).apply(tuple, axis=1)
        new_keys = set(new[keys].astype(str).apply(tuple, axis=1))
        combined = pd.concat(
            [old.loc[~old_keys.isin(new_keys)], new], ignore_index=True
        )
    else:
        combined = new
    keep = [c for c in ICI_COLS if c in combined.columns]
    combined = combined[keep]
    combined.to_csv(path, index=False)
    return path


def predictors_from_c_index(c_index: pd.DataFrame, acc_family: str, covar_set: str) -> list[str]:
    sub = c_index.loc[
        (c_index["acc_family"] == acc_family)
        & (c_index["covar_set"] == covar_set)
        & (c_index["predictor"] != "baseline")
    ]
    return sub["predictor"].drop_duplicates().tolist()


def evaluate_family(
    outcome: str,
    acc_family: str,
    covar_set: str,
    predictors: list[str],
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, float]]:
    """Fit baseline + each predictor; return ICI rows, quintile dict, n/events."""
    cox_cc, clinical_cols, duration_col, event_col = build_cox_cc(
        outcome, acc_family, covar_set, predictors
    )
    event = cox_cc[event_col].to_numpy()
    n = len(cox_cc)
    n_events = int(event.sum())
    quintiles: dict[str, pd.DataFrame] = {}
    rows = []

    def _one(name: str, cols: list[str]) -> None:
        cph = fit_unpen(cox_cc, cols, duration_col, event_col)
        p = pred_5y_risk(cph, cox_cc)
        quintiles[name] = quintile_points(p, event)
        metrics = ici_e50_e90(cph, cox_cc, duration_col, event_col)
        rows.append(
            {
                "acc_family": acc_family,
                "covar_set": covar_set,
                "predictor": name,
                "statistic_group": infer_statistic_group(name),
                "ici": metrics["ici"],
                "e50": metrics["e50"],
                "e90": metrics["e90"],
                "emax": metrics["emax"],
                "t_horizon": T_HORIZON,
                "n": n,
                "n_events": n_events,
            }
        )

    _one("baseline", clinical_cols)
    for pred in predictors:
        _one(pred, clinical_cols + [f"z_{pred}"])

    for name, qdf in quintiles.items():
        QUINTILE_CACHE[(outcome, acc_family, covar_set, name)] = qdf
    return pd.DataFrame(rows), quintiles, {"n": n, "n_events": n_events}


def top5_plus_baseline(c_index: pd.DataFrame, covar_set: str) -> pd.DataFrame:
    sub = c_index.loc[c_index["covar_set"] == covar_set].copy()
    ranked = (
        sub.loc[sub["predictor"] != "baseline"]
        .sort_values("delta_c_corrected", ascending=False, kind="mergesort")
        .head(5)
        .copy()
    )
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    win = ranked["acc_family"].iloc[0]
    base = sub.loc[
        (sub["acc_family"] == win) & (sub["predictor"] == "baseline")
    ].copy()
    base["rank"] = 0
    out = pd.concat([base, ranked], ignore_index=True)
    out.attrs["win_family"] = win
    return out


def run_all_ici(outcome: str) -> pd.DataFrame:
    results_dir = results_dir_for(outcome)
    c_index = pd.read_csv(results_dir / "c_index.csv")
    pieces = []
    for (fam, covar), grp in c_index.groupby(["acc_family", "covar_set"], sort=True):
        preds = predictors_from_c_index(c_index, fam, covar)
        if not preds:
            continue
        ici_df, _, _ = evaluate_family(outcome, fam, covar, preds)
        pieces.append(ici_df)
        upsert_ici(ici_df, outcome)
        print(
            f"{outcome} {fam} {covar}: {len(ici_df)} models, "
            f"n={int(ici_df['n'].iloc[0])} events={int(ici_df['n_events'].iloc[0])}"
        )
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
