"""Upsert survival analysis summary tables into ./results/.

CV package: cause-specific cardiovascular mortality notebooks
(heart disease or cerebrovascular / stroke; ucod_leading in {1, 5}) write here.
Schema matches acm/results_io.py for cross-package comparison.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"

DEFAULT_KEYS = ("acc_family", "covar_set")

C_INDEX_COLS = [
    "acc_family",
    "covar_set",
    "predictor",
    "statistic_group",
    "c_index",
    "c_index_lcl",
    "c_index_ucl",
    "optimism",
    "c_index_corrected",
    "delta_c",
    "delta_lcl",
    "delta_ucl",
    "boot_p",
    "optimism_delta",
    "delta_c_corrected",
    "delta_corr_lcl",
    "delta_corr_ucl",
    "n",
    "n_events",
    "n_boot",
    "seed",
    "lambda",
]

NESTED_HR_COLS = [
    "acc_family",
    "covar_set",
    "predictor",
    "statistic_group",
    "hr_per_sd",
    "hr_lcl",
    "hr_ucl",
    "p_value",
    "n",
    "n_events",
    "n_boot",
    "seed",
    "lambda",
]

FINE_GRAY_HR_COLS = [
    "acc_family",
    "covar_set",
    "predictor",
    "statistic_group",
    "hr_per_sd",
    "hr_lcl",
    "hr_ucl",
    "hr_p",
    "shr_per_sd",
    "shr_lcl",
    "shr_ucl",
    "shr_p",
    "shr_over_hr",
    "log_hr_diff",
    "n",
    "n_events",
    "n_cv_events",
    "n_competing",
    "n_boot",
    "seed",
    "lambda",
]

IDI_NRI_COLS = [
    "acc_family",
    "covar_set",
    "predictor",
    "statistic_group",
    "metric",
    "estimate",
    "lcl",
    "ucl",
    "boot_p",
    "optimism",
    "estimate_corrected",
    "corrected_lcl",
    "corrected_ucl",
    "n",
    "n_events",
    "n_boot",
    "seed",
    "lambda",
]

CALIBRATION_COLS = [
    "acc_family",
    "covar_set",
    "predictor",
    "statistic_group",
    "n_groups",
    "chi2",
    "df",
    "p",
    "n_groups_used",
    "n",
    "n_events",
    "n_boot",
    "seed",
    "lambda",
]


def infer_statistic_group(predictor: str) -> str:
    """Map a raw predictor name to a canonical statistic_group role."""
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
    if p == "steps_500":
        return "steps_500"
    return predictor


def statistic_group_map(predictors) -> dict:
    return {p: infer_statistic_group(p) for p in predictors}


def predictor_from_model(model: str) -> str:
    if model == "baseline":
        return "baseline"
    if isinstance(model, str) and model.startswith("baseline + "):
        return model[len("baseline + ") :]
    return str(model)


def upsert_results(df: pd.DataFrame, filename: str, keys=DEFAULT_KEYS) -> Path:
    """Drop existing rows matching keys, append df, write CSV under results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    new = df.copy()
    key_list = list(keys)
    for k in key_list:
        if k not in new.columns:
            raise KeyError(f"upsert key {k!r} missing from frame for {filename}")

    if path.exists():
        old = pd.read_csv(path)
        old_keys = old[key_list].astype(str).apply(tuple, axis=1)
        new_keys = set(new[key_list].astype(str).apply(tuple, axis=1))
        combined = pd.concat(
            [old.loc[~old_keys.isin(new_keys)], new], ignore_index=True
        )
    else:
        combined = new

    combined.to_csv(path, index=False)
    return path


def _provenance(n, n_events, n_boot, seed, lam):
    return {
        "n": int(n),
        "n_events": int(n_events),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "lambda": float(lam) if lam is not None and pd.notna(lam) else float("nan"),
    }


def _add_tags(df, acc_family, covar_set, statistic_group, prov):
    out = df.copy()
    out.insert(0, "acc_family", acc_family)
    out.insert(1, "covar_set", covar_set)
    if "statistic_group" not in out.columns:
        out.insert(2, "statistic_group", statistic_group)
    for k, v in prov.items():
        out[k] = v
    return out


def save_c_index(
    c_index_nested: pd.DataFrame,
    c_index_delta: pd.DataFrame,
    *,
    acc_family: str,
    covar_set: str,
    statistic_group: dict,
    n,
    n_events,
    n_boot,
    seed=42,
    lam=None,
    keys=DEFAULT_KEYS,
) -> Path:
    rows = []
    delta = c_index_delta.set_index("predictor") if c_index_delta is not None else None
    opt_cols = ["optimism", "c_index_corrected"]
    delta_opt = [
        "optimism_delta",
        "delta_c_corrected",
        "delta_corr_lcl",
        "delta_corr_ucl",
    ]
    for _, r in c_index_nested.iterrows():
        pred = predictor_from_model(r["model"])
        row = {
            "predictor": pred,
            "statistic_group": statistic_group.get(pred, infer_statistic_group(pred)),
            "c_index": float(r["c_index"]),
            "c_index_lcl": float(r["c_index_lcl"]),
            "c_index_ucl": float(r["c_index_ucl"]),
            "optimism": float(r["optimism"]) if "optimism" in r.index and pd.notna(r.get("optimism")) else float("nan"),
            "c_index_corrected": (
                float(r["c_index_corrected"])
                if "c_index_corrected" in r.index and pd.notna(r.get("c_index_corrected"))
                else float("nan")
            ),
            "delta_c": float("nan"),
            "delta_lcl": float("nan"),
            "delta_ucl": float("nan"),
            "boot_p": float("nan"),
            "optimism_delta": float("nan"),
            "delta_c_corrected": float("nan"),
            "delta_corr_lcl": float("nan"),
            "delta_corr_ucl": float("nan"),
        }
        if pred != "baseline" and delta is not None and pred in delta.index:
            d = delta.loc[pred]
            row["delta_c"] = float(d["delta_c"])
            row["delta_lcl"] = float(d["delta_lcl"])
            row["delta_ucl"] = float(d["delta_ucl"])
            row["boot_p"] = float(d["boot_p"])
            for c in delta_opt:
                if c in d.index and pd.notna(d[c]):
                    row[c] = float(d[c])
        rows.append(row)

    frame = pd.DataFrame(rows)
    frame = _add_tags(
        frame, acc_family, covar_set, None, _provenance(n, n_events, n_boot, seed, lam)
    )
    # statistic_group already in frame
    frame = frame[[c for c in C_INDEX_COLS if c in frame.columns]]
    return upsert_results(frame, "c_index.csv", keys=keys)


def save_nested_hr(
    nested_summary: pd.DataFrame,
    *,
    acc_family: str,
    covar_set: str,
    statistic_group: dict,
    n,
    n_events,
    n_boot,
    seed=42,
    lam=None,
) -> Path:
    cols = ["predictor", "hr_per_sd", "hr_lcl", "hr_ucl", "p_value"]
    frame = nested_summary[cols].copy()
    frame["statistic_group"] = frame["predictor"].map(
        lambda p: statistic_group.get(p, infer_statistic_group(p))
    )
    frame = _add_tags(
        frame, acc_family, covar_set, None, _provenance(n, n_events, n_boot, seed, lam)
    )
    frame = frame[[c for c in NESTED_HR_COLS if c in frame.columns]]
    return upsert_results(frame, "nested_hr.csv")


def save_fine_gray_hr(
    fg_summary: pd.DataFrame,
    *,
    acc_family: str,
    covar_set: str,
    statistic_group: dict,
    n,
    n_events,
    n_boot=0,
    seed=42,
    lam=None,
) -> Path:
    """Upsert joint Cox HR vs Fine-Gray SHR rows into fine_gray_hr.csv."""
    value_cols = [
        "predictor",
        "hr_per_sd",
        "hr_lcl",
        "hr_ucl",
        "hr_p",
        "shr_per_sd",
        "shr_lcl",
        "shr_ucl",
        "shr_p",
        "shr_over_hr",
        "log_hr_diff",
    ]
    optional = ["n_cv_events", "n_competing"]
    cols = value_cols + [c for c in optional if c in fg_summary.columns]
    frame = fg_summary[cols].copy()
    frame["statistic_group"] = frame["predictor"].map(
        lambda p: statistic_group.get(p, infer_statistic_group(p))
    )
    if "n_cv_events" not in frame.columns:
        frame["n_cv_events"] = int(n_events)
    if "n_competing" not in frame.columns:
        frame["n_competing"] = float("nan")
    frame = _add_tags(
        frame, acc_family, covar_set, None, _provenance(n, n_events, n_boot, seed, lam)
    )
    # Prefer per-row n from fg_summary when present
    if "n" in fg_summary.columns:
        frame["n"] = fg_summary["n"].to_numpy()
    if "n_events" in fg_summary.columns:
        frame["n_events"] = fg_summary["n_events"].to_numpy()
    elif "n_cv_events" in fg_summary.columns:
        frame["n_events"] = fg_summary["n_cv_events"].to_numpy()
    frame = frame[[c for c in FINE_GRAY_HR_COLS if c in frame.columns]]
    return upsert_results(
        frame, "fine_gray_hr.csv", keys=("acc_family", "covar_set", "predictor")
    )


def save_idi_nri(
    idi_nri_ci: pd.DataFrame,
    *,
    acc_family: str,
    covar_set: str,
    statistic_group: dict,
    n,
    n_events,
    n_boot,
    seed=42,
    lam=None,
) -> Path:
    frame = idi_nri_ci.copy()
    frame["statistic_group"] = frame["predictor"].map(
        lambda p: statistic_group.get(p, infer_statistic_group(p))
    )
    frame = _add_tags(
        frame, acc_family, covar_set, None, _provenance(n, n_events, n_boot, seed, lam)
    )
    keep = [c for c in IDI_NRI_COLS if c in frame.columns]
    frame = frame[keep]
    return upsert_results(frame, "idi_nri.csv")


def save_calibration(
    cal_summary: pd.DataFrame,
    n_groups: int,
    *,
    acc_family: str,
    covar_set: str,
    statistic_group: dict,
    n,
    n_events,
    n_boot,
    seed=42,
    lam=None,
) -> Path:
    """Upsert calibration rows for one grouping; key includes n_groups."""
    rows = []
    for _, r in cal_summary.iterrows():
        pred = predictor_from_model(r["model"])
        rows.append(
            {
                "predictor": pred,
                "statistic_group": statistic_group.get(pred, infer_statistic_group(pred)),
                "n_groups": int(n_groups),
                "chi2": float(r["chi2"]),
                "df": float(r["df"]),
                "p": float(r["p"]),
                "n_groups_used": int(r["n_groups_used"]) if "n_groups_used" in r.index else int(n_groups),
            }
        )
    frame = pd.DataFrame(rows)
    frame = _add_tags(
        frame, acc_family, covar_set, None, _provenance(n, n_events, n_boot, seed, lam)
    )
    # overwrite n from cal if present
    if "n" in cal_summary.columns:
        frame["n"] = int(cal_summary["n"].iloc[0])
    frame = frame[[c for c in CALIBRATION_COLS if c in frame.columns]]
    return upsert_results(
        frame, "calibration.csv", keys=("acc_family", "covar_set", "n_groups")
    )


_CALIBRATION_GROUP_LABELS = {3: "tertiles", 5: "quintiles", 10: "deciles"}
CALIBRATION_PLOTS_DIR = HERE / "calibration-plots"


def covar_set_filename_label(covar_set: str) -> str:
    if covar_set == "full":
        return "fullcovar"
    if covar_set == "small":
        return "smallcovar"
    return str(covar_set)


def calibration_group_label(n_groups: int) -> str:
    try:
        return _CALIBRATION_GROUP_LABELS[int(n_groups)]
    except KeyError as e:
        raise ValueError(
            f"Unsupported n_groups for calibration plots: {n_groups}"
        ) from e


def _sanitize_filename_part(part: str) -> str:
    return re.sub(r"[^\w.\-]+", "_", str(part))


def save_all_calibration_plots(
    cal_by_group,
    cal_summary: pd.DataFrame,
    cal_risks,
    n_groups: int,
    *,
    acc_family: str,
    covar_set: str,
    n_cal: int,
    out_dir: Path | None = None,
    file_tag: str | None = None,
) -> list[Path]:
    """Save one Nam-D'Agostino calibration PNG per model; no inline display."""
    out_dir = CALIBRATION_PLOTS_DIR if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    group_word = calibration_group_label(n_groups)
    covar_word = covar_set_filename_label(covar_set)
    suffix = f"_{file_tag}" if file_tag else ""

    saved: list[Path] = []
    for name in cal_risks:
        bg = cal_by_group[name]
        label = name if name == "baseline" else f"baseline + {name}"
        row = cal_summary.loc[cal_summary["model"] == label].iloc[0]

        pred_slug = _sanitize_filename_part(name)
        fname = f"{acc_family}_{covar_word}_{pred_slug}_{group_word}{suffix}.png"
        path = out_dir / fname

        fig, ax = plt.subplots(figsize=(3.4, 3.2))
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=0.9)
        ax.scatter(bg["p_mean"], bg["o_mean"], s=40, color="steelblue", zorder=3)
        for _, r in bg.iterrows():
            ax.annotate(
                str(int(r["group"])),
                (r["p_mean"], r["o_mean"]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7,
                color="0.35",
            )
        lim = max(bg["p_mean"].max(), bg["o_mean"].max(), 0.05) * 1.15
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel("Mean predicted 5y risk")
        ax.set_ylabel("Observed event rate")
        ax.set_title(
            f"{label}\nNam-D'Agostino ({group_word}, n={n_cal})",
            fontsize=9,
        )
        chi2_text = (
            f"$\\chi^2$ = {row['chi2']:.2f}, df = {int(row['df'])}, p = {row['p']:.3g}"
        )
        ax.text(
            0.05,
            0.95,
            chi2_text,
            transform=ax.transAxes,
            fontsize=8,
            verticalalignment="top",
            bbox=dict(
                boxstyle="round",
                facecolor="white",
                alpha=0.85,
                edgecolor="0.8",
            ),
        )
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")
        saved.append(path)
    return saved


def save_c_index_and_hr(
    c_index_nested,
    c_index_delta,
    nested_summary,
    *,
    acc_family,
    covar_set,
    statistic_group,
    n,
    n_events,
    n_boot,
    seed=42,
    lam=None,
    c_index_keys=DEFAULT_KEYS,
):
    p1 = save_c_index(
        c_index_nested,
        c_index_delta,
        acc_family=acc_family,
        covar_set=covar_set,
        statistic_group=statistic_group,
        n=n,
        n_events=n_events,
        n_boot=n_boot,
        seed=seed,
        lam=lam,
        keys=c_index_keys,
    )
    p2 = save_nested_hr(
        nested_summary,
        acc_family=acc_family,
        covar_set=covar_set,
        statistic_group=statistic_group,
        n=n,
        n_events=n_events,
        n_boot=n_boot,
        seed=seed,
        lam=lam,
    )
    return p1, p2
