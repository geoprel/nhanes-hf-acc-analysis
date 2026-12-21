"""Unified nested Cox bootstrap: Harrell optimism for C-index, IDI, and NRI.

Uses the same ``fit_nested`` specification (ridge on clinical, ACC unpenalized)
for every metric in a single bootstrap loop.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

T_HORIZON_DEFAULT = 60.0
NRI_CUT_PRIMARY_DEFAULT = 0.30
NRI_CUT_HARPER_DEFAULT = 0.10

IDI_METRIC_KEYS = [
    "idi",
    "nri_continuous",
    "nri_continuous_event",
    "nri_continuous_nonevent",
    "nri_30",
    "nri_30_event",
    "nri_30_nonevent",
    "nri_10",
    "nri_10_event",
    "nri_10_nonevent",
]


def pred_5y_risk(cph, df, t=T_HORIZON_DEFAULT):
    surv = cph.predict_survival_function(df, times=[t])
    return 1.0 - surv.iloc[0].to_numpy(dtype=float)


def idi(p_old, p_new, event):
    ev = np.asarray(event, dtype=bool)
    return (p_new[ev].mean() - p_old[ev].mean()) - (p_new[~ev].mean() - p_old[~ev].mean())


def nri_continuous(p_old, p_new, event):
    ev = np.asarray(event, dtype=bool)
    up = p_new > p_old
    down = p_new < p_old
    nri_e = up[ev].mean() - down[ev].mean()
    nri_n = down[~ev].mean() - up[~ev].mean()
    return nri_e + nri_n, nri_e, nri_n


def nri_categorical(p_old, p_new, event, tau):
    ev = np.asarray(event, dtype=bool)
    up = (p_old < tau) & (p_new >= tau)
    down = (p_old >= tau) & (p_new < tau)
    nri_e = up[ev].mean() - down[ev].mean()
    nri_n = down[~ev].mean() - up[~ev].mean()
    counts = {
        "n_event": int(ev.sum()),
        "n_nonevent": int((~ev).sum()),
        "event_up": int(up[ev].sum()),
        "event_down": int(down[ev].sum()),
        "nonevent_down": int(down[~ev].sum()),
        "nonevent_up": int(up[~ev].sum()),
    }
    return nri_e + nri_n, nri_e, nri_n, counts


def idi_nri_from_probs(
    p_old,
    p_new,
    event,
    nri_cut_primary=NRI_CUT_PRIMARY_DEFAULT,
    nri_cut_harper=NRI_CUT_HARPER_DEFAULT,
):
    nri_c, nri_c_e, nri_c_n = nri_continuous(p_old, p_new, event)
    nri_30, nri_30_e, nri_30_n, c30 = nri_categorical(
        p_old, p_new, event, nri_cut_primary
    )
    nri_10, nri_10_e, nri_10_n, c10 = nri_categorical(
        p_old, p_new, event, nri_cut_harper
    )
    return {
        "idi": idi(p_old, p_new, event),
        "nri_continuous": nri_c,
        "nri_continuous_event": nri_c_e,
        "nri_continuous_nonevent": nri_c_n,
        "nri_30": nri_30,
        "nri_30_event": nri_30_e,
        "nri_30_nonevent": nri_30_n,
        "nri_10": nri_10,
        "nri_10_event": nri_10_e,
        "nri_10_nonevent": nri_10_n,
        **{f"c30_{k}": v for k, v in c30.items()},
        **{f"c10_{k}": v for k, v in c10.items()},
    }


def _concordance_on(cph, df, model_cols, duration_col, event_col):
    use = df[list(model_cols) + [duration_col, event_col]]
    return float(cph.score(use, scoring_method="concordance_index"))


def nested_pair_metrics(
    cph_old,
    cph_new,
    df,
    clinical_cols,
    zcol,
    duration_col,
    event_col,
    t_horizon=T_HORIZON_DEFAULT,
    nri_cut_primary=NRI_CUT_PRIMARY_DEFAULT,
    nri_cut_harper=NRI_CUT_HARPER_DEFAULT,
):
    old_cols = list(clinical_cols)
    new_cols = list(clinical_cols) + [zcol]
    c_old = _concordance_on(cph_old, df, old_cols, duration_col, event_col)
    c_new = _concordance_on(cph_new, df, new_cols, duration_col, event_col)
    event = df[event_col].to_numpy()
    p_old = pred_5y_risk(cph_old, df, t_horizon)
    p_new = pred_5y_risk(cph_new, df, t_horizon)
    stats = idi_nri_from_probs(
        p_old, p_new, event, nri_cut_primary, nri_cut_harper
    )
    out = {
        "c_base": c_old,
        "c_new": c_new,
        "delta_c": c_new - c_old,
    }
    for k in IDI_METRIC_KEYS:
        out[k] = stats[k]
    return out


def _boot_ci_row(predictor, key, estimate, draws, optimism_draws):
    finite = np.isfinite(draws)
    d = draws[finite]
    boot_p = (
        np.nan
        if d.size == 0
        else float(2 * min((d > 0).mean(), (d < 0).mean()))
    )
    mean_opt = float(np.nanmean(optimism_draws))
    corrected_boot = draws - optimism_draws
    return {
        "predictor": predictor,
        "metric": key,
        "estimate": estimate,
        "lcl": float(np.nanpercentile(draws, 2.5)),
        "ucl": float(np.nanpercentile(draws, 97.5)),
        "boot_p": boot_p,
        "n_valid": int(finite.sum()),
        "optimism": mean_opt,
        "estimate_corrected": float(estimate - mean_opt),
        "corrected_lcl": float(np.nanpercentile(corrected_boot, 2.5)),
        "corrected_ucl": float(np.nanpercentile(corrected_boot, 97.5)),
    }


def build_idi_apparent_estimates(
    cox_cc,
    clinical_cols,
    predictors,
    acc_z_cols,
    fit_nested,
    duration_col,
    event_col,
    idi_metric_keys=None,
    t_horizon=T_HORIZON_DEFAULT,
    nri_cut_primary=NRI_CUT_PRIMARY_DEFAULT,
    nri_cut_harper=NRI_CUT_HARPER_DEFAULT,
):
    """Apparent IDI/NRI metrics on ``cox_cc`` with nested ridge fits."""
    if idi_metric_keys is None:
        idi_metric_keys = list(IDI_METRIC_KEYS)
    rows = []
    cph_b = fit_nested(cox_cc, clinical_cols)
    for var, zcol in zip(predictors, acc_z_cols):
        cph_n = fit_nested(cox_cc, list(clinical_cols) + [zcol])
        m = nested_pair_metrics(
            cph_b,
            cph_n,
            cox_cc,
            clinical_cols,
            zcol,
            duration_col,
            event_col,
            t_horizon,
            nri_cut_primary,
            nri_cut_harper,
        )
        row = {"predictor": var}
        for k in idi_metric_keys:
            row[k] = m[k]
        rows.append(row)
    return pd.DataFrame(rows)


def nested_bootstrap_with_optimism(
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
    idi_apparent=None,
    compute_idi_nri=True,
    t_horizon=T_HORIZON_DEFAULT,
    nri_cut_primary=NRI_CUT_PRIMARY_DEFAULT,
    nri_cut_harper=NRI_CUT_HARPER_DEFAULT,
    idi_metric_keys=None,
):
    """Paired bootstrap for nested Cox models with Harrell optimism.

    Returns
    -------
    c_index_nested, c_index_delta, optimism_summary, idi_nri_ci
    ``idi_nri_ci`` is empty when ``compute_idi_nri`` is False or ``idi_apparent`` is None.
    """
    if idi_metric_keys is None:
        idi_metric_keys = list(IDI_METRIC_KEYS)

    n_cc = len(cox_cc)
    rng = np.random.default_rng(seed)
    orig_base_cols = list(clinical_cols)

    boot_c_base = np.empty(n_boot)
    boot_c_acc = {var: np.empty(n_boot) for var in predictors}
    opt_c_base = np.empty(n_boot)
    opt_c_acc = {var: np.empty(n_boot) for var in predictors}
    opt_delta = {var: np.empty(n_boot) for var in predictors}

    boot_idi = {
        var: {k: np.empty(n_boot) for k in idi_metric_keys} for var in predictors
    }
    opt_idi = {
        var: {k: np.empty(n_boot) for k in idi_metric_keys} for var in predictors
    }

    for b in range(n_boot):
        samp = cox_cc.iloc[rng.integers(0, n_cc, n_cc)].reset_index(drop=True)
        try:
            cph_b = fit_nested(samp, clinical_cols)
            boot_c_base[b] = float(cph_b.concordance_index_)
            c_orig_base = _concordance_on(
                cph_b, cox_cc, orig_base_cols, duration_col, event_col
            )
            opt_c_base[b] = boot_c_base[b] - c_orig_base
        except Exception:
            boot_c_base[b] = np.nan
            opt_c_base[b] = np.nan
            c_orig_base = np.nan
            cph_b = None

        for var, zcol in zip(predictors, acc_z_cols):
            cols = list(clinical_cols) + [zcol]
            if cph_b is None:
                boot_c_acc[var][b] = np.nan
                opt_c_acc[var][b] = np.nan
                opt_delta[var][b] = np.nan
                if compute_idi_nri:
                    for k in idi_metric_keys:
                        boot_idi[var][k][b] = np.nan
                        opt_idi[var][k][b] = np.nan
                continue
            try:
                cph_a = fit_nested(samp, cols)
                boot_c_acc[var][b] = float(cph_a.concordance_index_)
                c_orig_acc = _concordance_on(
                    cph_a, cox_cc, cols, duration_col, event_col
                )
                opt_c_acc[var][b] = boot_c_acc[var][b] - c_orig_acc
                if np.isfinite(c_orig_base) and np.isfinite(c_orig_acc):
                    d_boot = boot_c_acc[var][b] - boot_c_base[b]
                    d_orig = c_orig_acc - c_orig_base
                    opt_delta[var][b] = d_boot - d_orig
                else:
                    opt_delta[var][b] = np.nan

                if compute_idi_nri:
                    m_draw = nested_pair_metrics(
                        cph_b,
                        cph_a,
                        samp,
                        clinical_cols,
                        zcol,
                        duration_col,
                        event_col,
                        t_horizon,
                        nri_cut_primary,
                        nri_cut_harper,
                    )
                    m_orig = nested_pair_metrics(
                        cph_b,
                        cph_a,
                        cox_cc,
                        clinical_cols,
                        zcol,
                        duration_col,
                        event_col,
                        t_horizon,
                        nri_cut_primary,
                        nri_cut_harper,
                    )
                    for k in idi_metric_keys:
                        boot_idi[var][k][b] = m_draw[k]
                        opt_idi[var][k][b] = m_draw[k] - m_orig[k]
            except Exception:
                boot_c_acc[var][b] = np.nan
                opt_c_acc[var][b] = np.nan
                opt_delta[var][b] = np.nan
                if compute_idi_nri:
                    for k in idi_metric_keys:
                        boot_idi[var][k][b] = np.nan
                        opt_idi[var][k][b] = np.nan

    mean_opt_base = float(np.nanmean(opt_c_base))
    c_base_corr = c_base_hat - mean_opt_base

    c_rows = [
        {
            "model": "baseline",
            "c_index": c_base_hat,
            "c_index_lcl": float(np.nanpercentile(boot_c_base, 2.5)),
            "c_index_ucl": float(np.nanpercentile(boot_c_base, 97.5)),
            "optimism": mean_opt_base,
            "c_index_corrected": c_base_corr,
        }
    ]
    for v in predictors:
        c_hat = float(
            nested_summary.loc[nested_summary["predictor"] == v, "c_index"].iloc[0]
        )
        mean_opt = float(np.nanmean(opt_c_acc[v]))
        c_rows.append(
            {
                "model": f"baseline + {v}",
                "c_index": c_hat,
                "c_index_lcl": float(np.nanpercentile(boot_c_acc[v], 2.5)),
                "c_index_ucl": float(np.nanpercentile(boot_c_acc[v], 97.5)),
                "optimism": mean_opt,
                "c_index_corrected": c_hat - mean_opt,
            }
        )
    c_index_nested = pd.DataFrame(c_rows)

    delta_rows = []
    for var in predictors:
        delta = boot_c_acc[var] - boot_c_base
        d_hat = float(
            nested_summary.loc[nested_summary["predictor"] == var, "c_index"].iloc[0]
            - c_base_hat
        )
        finite = np.isfinite(delta)
        d = delta[finite]
        boot_p = (
            np.nan
            if d.size == 0
            else float(2 * min((d > 0).mean(), (d < 0).mean()))
        )
        mean_opt_d = float(np.nanmean(opt_delta[var]))
        d_corr = d_hat - mean_opt_d
        d_corr_boot = delta - opt_delta[var]
        delta_rows.append(
            {
                "predictor": var,
                "delta_c": d_hat,
                "delta_lcl": float(np.nanpercentile(delta, 2.5)),
                "delta_ucl": float(np.nanpercentile(delta, 97.5)),
                "boot_p": boot_p,
                "optimism_delta": mean_opt_d,
                "delta_c_corrected": d_corr,
                "delta_corr_lcl": float(np.nanpercentile(d_corr_boot, 2.5)),
                "delta_corr_ucl": float(np.nanpercentile(d_corr_boot, 97.5)),
            }
        )
    c_index_delta = pd.DataFrame(delta_rows)

    opt_rows = [
        {
            "model": "baseline",
            "apparent_c": c_base_hat,
            "mean_optimism": mean_opt_base,
            "corrected_c": c_base_corr,
        }
    ]
    for v in predictors:
        c_hat = float(
            nested_summary.loc[nested_summary["predictor"] == v, "c_index"].iloc[0]
        )
        mean_opt = float(np.nanmean(opt_c_acc[v]))
        opt_rows.append(
            {
                "model": f"baseline + {v}",
                "apparent_c": c_hat,
                "mean_optimism": mean_opt,
                "corrected_c": c_hat - mean_opt,
            }
        )
    optimism_summary = pd.DataFrame(opt_rows)

    if compute_idi_nri and idi_apparent is None:
        idi_apparent = build_idi_apparent_estimates(
            cox_cc,
            clinical_cols,
            predictors,
            acc_z_cols,
            fit_nested,
            duration_col,
            event_col,
            idi_metric_keys,
            t_horizon,
            nri_cut_primary,
            nri_cut_harper,
        )

    idi_rows = []
    if compute_idi_nri and idi_apparent is not None:
        for var in predictors:
            hat_row = idi_apparent.loc[idi_apparent["predictor"] == var].iloc[0]
            for key in idi_metric_keys:
                est = float(hat_row[key])
                idi_rows.append(
                    _boot_ci_row(
                        var,
                        key,
                        est,
                        boot_idi[var][key],
                        opt_idi[var][key],
                    )
                )
    idi_nri_ci = pd.DataFrame(idi_rows)

    return c_index_nested, c_index_delta, optimism_summary, idi_nri_ci