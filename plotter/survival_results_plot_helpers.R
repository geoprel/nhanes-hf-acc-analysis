# Shared helpers for ACM/CVM survival PowerPoint result plotters.

COMMON_STATS <- c("mean", "peak30", "p95", "p99", "max")
# BART H1 roles only (no mid-percentiles)
COMMON_STATS_BART <- c("mean", "peak30", "p99", "max")

# Protective MDE HR (per 1 SD) by outcome × covariate-set scenario
MDE_HR <- c(
  `cvm-full` = 0.59,
  `cvm-smallcovar` = 0.62,
  `acm-full` = 0.69,
  `acm-smallcovar` = 0.72
)

cfg_hr <- list(
  ref = 1, log = TRUE,
  label = "Hazard ratio per SD", short = "HR per SD"
)
cfg_fg_hr <- list(
  ref = 1, log = TRUE,
  label = "Fine-Gray SHR per SD", short = "Fine-Gray SHR per SD"
)
cfg_delta_c <- list(
  ref = 0, log = FALSE,
  label = "Optimism-corrected ΔC vs baseline", short = "ΔC (corrected)"
)
cfg_optimism_delta <- list(
  ref = 0, log = FALSE,
  label = "Optimism of ΔC vs baseline", short = "ΔC optimism"
)
cfg_idi <- list(
  ref = 0, log = FALSE,
  label = "Integrated Discrimination Index", short = "IDI"
)
cfg_nri_30 <- list(
  ref = 0, log = FALSE,
  label = "NRI at 30% Event Rate", short = "NRI-30%"
)
cfg_nri_cont <- list(
  ref = 0, log = FALSE,
  label = "Continuous Net Reclassification Index", short = "NRI (Continuous)"
)
cfg_chi2 <- list(
  ref = stats::qchisq(0.95, df = 4), log = FALSE,
  label = "Calibration χ²", short = "Calibration χ²"
)

GROUP_VAR_LABELS <- c(
  acc_family = "ACC family",
  statistic_group = "statistic group"
)

ACC_FAMILY_DISPLAY <- c(
  enmo = "ENMO",
  svm = "SVM",
  ac = "AC",
  mims = "MIMS",
  mad = "MAD",
  rfsteps = "RF-steps",
  sslsteps = "SSL-steps",
  baseline = "Baseline"
)

STATISTIC_DISPLAY <- c(
  mean = "Mean",
  peak30 = "P30CAD",
  p95 = "P95",
  p99 = "P99",
  max = "Max",
  p100 = "Max"
)

group_var_label <- function(group_nm) {
  out <- unname(GROUP_VAR_LABELS[group_nm])
  if (is.na(out)) group_nm else out
}

format_acc_family_display <- function(x) {
  x <- as.character(x)
  out <- unname(ACC_FAMILY_DISPLAY[x])
  out[is.na(out)] <- toupper(x[is.na(out)])
  out
}

format_statistic_display <- function(x) {
  x <- as.character(x)
  out <- unname(STATISTIC_DISPLAY[x])
  miss <- is.na(out)
  if (any(miss)) {
    out[miss] <- x[miss]
  }
  out
}

#' Forest y-axis text: statistic names within family facets, family names within statistic facets.
plot_row_label <- function(df, group_nm) {
  if (!all(c("statistic_group", "acc_family", "predictor") %in% names(df))) {
    return(as.character(df$predictor))
  }
  is_bl <- df$predictor == "baseline" | df$statistic_group == "baseline"
  if (identical(group_nm, "acc_family")) {
    out <- format_statistic_display(df$statistic_group)
    out[is_bl] <- "Baseline"
    return(out)
  }
  if (identical(group_nm, "statistic_group")) {
    out <- format_acc_family_display(df$acc_family)
    out[is_bl] <- "Baseline"
    return(out)
  }
  as.character(df$predictor)
}

format_group_level_display <- function(x, group_nm) {
  if (identical(group_nm, "acc_family")) {
    format_acc_family_display(x)
  } else if (identical(group_nm, "statistic_group")) {
    format_statistic_display(x)
  } else {
    as.character(x)
  }
}

facet_labeller_for <- function(group_nm) {
  fmt <- if (identical(group_nm, "acc_family")) {
    format_acc_family_display
  } else if (identical(group_nm, "statistic_group")) {
    format_statistic_display
  } else {
    function(vals) as.character(vals)
  }
  labeller_args <- stats::setNames(list(fmt), group_nm)
  rlang::exec(ggplot2::labeller, !!!labeller_args)
}

scale_labels_for_var <- function(var_nm) {
  if (identical(var_nm, "acc_family")) {
    format_acc_family_display
  } else if (identical(var_nm, "statistic_group")) {
    format_statistic_display
  } else {
    function(x) as.character(x)
  }
}

standardize_predictors <- function(data, dedupe_baseline = FALSE) {
  data <- data %>%
    dplyr::filter(statistic_group != "steps_500") %>%
    dplyr::mutate(predictor = gsub("1min_", "", predictor, fixed = TRUE))

  if (dedupe_baseline && "statistic_group" %in% names(data)) {
    data <- data %>%
      dplyr::group_by(statistic_group == "baseline") %>%
      dplyr::slice(if (dplyr::first(statistic_group == "baseline")) 1 else seq_len(dplyr::n())) %>%
      dplyr::ungroup() %>%
      dplyr::mutate(
        acc_family = dplyr::if_else(
          statistic_group == "baseline", NA_character_, acc_family
        )
      )
  }

  data %>%
    dplyr::mutate(
      predictor = dplyr::case_when(
        acc_family == "rfsteps" & predictor == "mean_daily_steps" ~ "mean_daily_rf_steps",
        acc_family == "rfsteps" & predictor == "max_steps" ~ "max_rf_steps",
        acc_family == "rfsteps" & predictor == "peak_30_min_steps" ~ "peak_30_min_rf_steps",
        acc_family == "sslsteps" & predictor == "mean_daily_steps" ~ "mean_daily_ssl_steps",
        acc_family == "sslsteps" & predictor == "peak_30_min_steps" ~ "peak_30_min_ssl_steps",
        acc_family == "sslsteps" & predictor == "max_steps" ~ "max_ssl_steps",
        acc_family == "ac" & grepl("^p[0-9]+$", predictor) ~
          paste0(predictor, "_ac"),
        acc_family == "mims" & grepl("^p[0-9]+$", predictor) ~
          paste0(predictor, "_mims"),
        acc_family == "rfsteps" & grepl("^p[0-9]+$", predictor) ~
          paste0(predictor, "_rf_steps"),
        acc_family == "sslsteps" & grepl("^p[0-9]+$", predictor) ~
          paste0(predictor, "_ssl_steps"),
        TRUE ~ predictor
      )
    )
}

load_survival_results <- function(results_dir, covar_set) {
  stopifnot(covar_set %in% c("full", "small"))

  read_filtered <- function(file, extra = identity) {
    read.csv(file.path(results_dir, file)) %>%
      dplyr::filter(covar_set == !!covar_set) %>%
      dplyr::filter(!(statistic_group%in% c("p70", "p75", "p80", "p85", "p90")))%>%
      extra() %>%
      standardize_predictors(dedupe_baseline = FALSE)
  }

  c_raw <- read.csv(file.path(results_dir, "c_index.csv")) %>%
    dplyr::filter(covar_set == !!covar_set) %>%
    dplyr::filter(!(statistic_group%in% c("p70", "p75", "p80", "p85", "p90")))%>%
    standardize_predictors(dedupe_baseline = TRUE)

  cal_raw <- read.csv(file.path(results_dir, "calibration.csv")) %>%
    dplyr::filter(covar_set == !!covar_set, n_groups == 5) %>%
    dplyr::filter(!(statistic_group%in% c("p70", "p75", "p80", "p85", "p90")))%>%
    standardize_predictors(dedupe_baseline = TRUE)

  idi_nri_raw <- read_filtered("idi_nri.csv")
  hr_raw <- read_filtered("nested_hr.csv")

  fg_compare_path <- file.path(results_dir, "fine_gray_hr_comparison.csv")
  
  fg_cs_raw <- if (file.exists(fg_compare_path)) {
    
    read.csv(fg_compare_path) %>%
      dplyr::mutate(
        acc_family = dplyr::recode(
          as.character(acc_family),
          "ENMO" = "enmo",
          "SVM" = "svm",
          "MAD" = "mad",
          "MIMS" = "mims",
          "AC" = "ac",
          "RF steps" = "rfsteps",
          "SSL steps" = "sslsteps"
        )
      ) %>%
      standardize_predictors(dedupe_baseline = FALSE)
    
  } else {
    NULL
  }
  
  # Extract Fine-Gray rows for the existing forest/ranking plotters
  fg_hr <- if (!is.null(fg_cs_raw)) {
    
    fg_cs_raw %>%
      dplyr::filter(model == "Fine-Gray") %>%
      dplyr::transmute(
        acc_family,
        predictor,
        statistic_group,
        est = HR,
        lo = lower_95,
        hi = upper_95
      )
    
  } else {
    NULL
  }
  
  list(
    hr = hr_raw %>%
      dplyr::rename(est = hr_per_sd, lo = hr_lcl, hi = hr_ucl),
    
    fg_hr = fg_hr,
    fg_cs_raw = fg_cs_raw,
    delta_c = c_raw %>%
      dplyr::filter(statistic_group != "baseline") %>%
      dplyr::rename(
        est = delta_c_corrected,
        lo = delta_corr_lcl,
        hi = delta_corr_ucl
      ),
    optimism_delta = c_raw %>%
      dplyr::filter(statistic_group != "baseline") %>%
      dplyr::rename(est = optimism_delta) %>%
      dplyr::mutate(lo = NA_real_, hi = NA_real_),
    idi = idi_nri_raw %>%
      dplyr::filter(metric == "idi") %>%
      dplyr::rename(est = estimate, lo = lcl, hi = ucl),
    nri_cont = idi_nri_raw %>%
      dplyr::filter(metric == "nri_continuous") %>%
      dplyr::rename(est = estimate, lo = lcl, hi = ucl),
    nri_30 = idi_nri_raw %>%
      dplyr::filter(metric == "nri_30") %>%
      dplyr::rename(est = estimate, lo = lcl, hi = ucl),
    calibration = cal_raw %>%
      dplyr::rename(est = chi2) %>%
      dplyr::mutate(lo = NA_real_, hi = NA_real_)
  )
}

load_bart_results <- function(
    results_dir,
    covar_set,
    s_summary = c("mean", "median"),
    preset = "standard"
) {
  stopifnot(covar_set %in% c("full", "small"))
  s_summary <- match.arg(s_summary, several.ok = TRUE)

  filter_bart <- function(df) {
    out <- dplyr::filter(df, covar_set == !!covar_set)
    if ("s_summary" %in% names(out)) {
      out <- dplyr::filter(out, s_summary %in% !!s_summary)
    }
    if ("preset" %in% names(out) && !is.null(preset)) {
      out <- dplyr::filter(out, preset == !!preset)
    }
    out
  }

  read_filtered <- function(file, extra = identity) {
    read.csv(file.path(results_dir, file)) %>%
      filter_bart() %>%
      extra() %>%
      standardize_predictors(dedupe_baseline = FALSE)
  }

  c_raw <- read.csv(file.path(results_dir, "c_index.csv")) %>%
    filter_bart() %>%
    standardize_predictors(dedupe_baseline = TRUE)

  cal_raw <- read.csv(file.path(results_dir, "calibration.csv")) %>%
    filter_bart() %>%
    dplyr::filter(n_groups == 5) %>%
    standardize_predictors(dedupe_baseline = TRUE)

  idi_nri_raw <- read_filtered("idi_nri.csv")

  # Point estimates only (no bootstrap CIs in BART CSVs)
  list(
    delta_c = c_raw %>%
      dplyr::filter(statistic_group != "baseline") %>%
      dplyr::mutate(
        est = delta_c_corrected,
        lo = NA_real_,
        hi = NA_real_
      ),
    optimism_delta = c_raw %>%
      dplyr::filter(statistic_group != "baseline") %>%
      dplyr::mutate(
        est = optimism_delta,
        lo = NA_real_,
        hi = NA_real_
      ),
    idi = idi_nri_raw %>%
      dplyr::filter(metric == "idi") %>%
      dplyr::mutate(
        est = estimate,
        lo = NA_real_,
        hi = NA_real_
      ),
    nri_cont = idi_nri_raw %>%
      dplyr::filter(metric %in% c("nri", "nri_continuous")) %>%
      dplyr::mutate(
        est = estimate,
        lo = NA_real_,
        hi = NA_real_
      ),
    calibration = cal_raw %>%
      dplyr::mutate(
        est = chi2,
        lo = NA_real_,
        hi = NA_real_
      )
  )
}




theme_forest <- ggplot2::theme_minimal(base_size = 11) +
  ggplot2::theme(
    panel.grid.minor   = ggplot2::element_blank(),
    panel.grid.major.y = ggplot2::element_blank(),
    strip.text.y       = ggplot2::element_text(angle = 0, hjust = 0, face = "bold"),
    strip.background   = ggplot2::element_blank(),
    legend.position    = "none"
  )

forest_layers <- function(cfg, with_ci = TRUE, mde_hr = NULL, jitter = FALSE) {
  layers <- list(
    ggplot2::geom_vline(
      xintercept = cfg$ref, linetype = "dashed", colour = "grey40"
    )
  )
  if (!is.null(mde_hr) && length(mde_hr) == 1L && is.finite(mde_hr)) {
    layers <- c(
      layers,
      list(
        ggplot2::geom_vline(
          xintercept = mde_hr, linetype = "dotted", colour = "red"
        )
      )
    )
  }
  if (with_ci) {
    layers <- c(
      layers,
      list(
        ggplot2::geom_errorbar(
          orientation = "y", width = 0.25, linewidth = 0.5
        )
      )
    )
  }
  point_layer <- if (isTRUE(jitter)) {
    ggplot2::geom_point(
      size = 2,
      position = ggplot2::position_jitter(height = 0.2, width = 0, seed = 1)
    )
  } else {
    ggplot2::geom_point(size = 2)
  }
  layers <- c(layers, list(point_layer))
  if (isTRUE(cfg$log)) {
    layers <- c(layers, list(ggplot2::scale_x_log10()))
  }
  ci_lab <- if (with_ci) {
    paste0(" (95% CI", if (isTRUE(cfg$log)) ", log scale)" else ")")
  } else {
    if (isTRUE(cfg$log)) " (log scale)" else ""
  }
  layers <- c(
    layers,
    list(ggplot2::labs(x = paste0(cfg$label, ci_lab), y = NULL))
  )
  layers
}

# mean_diamond: FALSE | TRUE (all-values mean) | "dual" (all + matched-set means)
# baseline_point: if TRUE and a baseline row exists, add one black point in a
# top "baseline" facet (used for calibration χ² plots).
plot_by_group <- function(
    data,
    cfg,
    group,
    outcome_label = "",
    mde_hr = NULL,
    jitter = FALSE,
    mean_diamond = FALSE,
    baseline_point = FALSE,
    matched_stats = COMMON_STATS
) {
  group_quo <- rlang::enquo(group)
  group_nm <- rlang::as_name(group_quo)
  group_title <- group_var_label(group_nm)
  title_prefix <- if (nzchar(outcome_label)) paste0(outcome_label, ": ") else ""
  with_ci <- all(c("lo", "hi") %in% names(data)) &&
    !all(is.na(data$lo)) && !all(is.na(data$hi))
  dual_means <- identical(mean_diamond, "dual")
  show_means <- isTRUE(mean_diamond) || dual_means

  baseline_row <- NULL
  if (isTRUE(baseline_point) && "statistic_group" %in% names(data)) {
    bl <- data %>%
      dplyr::filter(statistic_group == "baseline", is.finite(est))
    if (nrow(bl) > 0) {
      baseline_row <- bl[1, , drop = FALSE]
    }
  }

  plot_df <- data %>%
    dplyr::filter(!is.na({{ group }})) %>%
    {
      if (isTRUE(baseline_point) && "statistic_group" %in% names(.)) {
        dplyr::filter(., statistic_group != "baseline")
      } else {
        .
      }
    }

  colour_values <- NULL
  if (!is.null(baseline_row) && nrow(plot_df) > 0) {
    other_levels <- unique(as.character(plot_df[[group_nm]]))
    bl_add <- baseline_row
    bl_add[[group_nm]] <- "baseline"
    bl_add$predictor <- "baseline"
    if ("lo" %in% names(bl_add)) bl_add$lo <- NA_real_
    if ("hi" %in% names(bl_add)) bl_add$hi <- NA_real_
    for (nm in names(plot_df)) {
      if (!nm %in% names(bl_add)) {
        bl_add[[nm]] <- if (nm %in% c("lo", "hi")) NA_real_ else NA
      }
    }
    plot_df <- dplyr::bind_rows(bl_add[names(plot_df)], plot_df)
    plot_df[[group_nm]] <- factor(
      plot_df[[group_nm]],
      levels = c("baseline", other_levels)
    )
    # Black for baseline; default hue palette for the rest
    n_other <- length(other_levels)
    other_cols <- if (n_other > 0) {
      stats::setNames(scales::hue_pal()(n_other), other_levels)
    } else {
      character()
    }
    colour_values <- c(baseline = "black", other_cols)
  }

  plot_df <- plot_df %>%
    dplyr::mutate(
      row_label = plot_row_label(., group_nm),
      row_label = forcats::fct_reorder(row_label, est)
    )

  p <- ggplot2::ggplot(
    plot_df,
    ggplot2::aes(
      x = est, y = row_label, xmin = lo, xmax = hi, colour = {{ group }}
    )
  ) +
    forest_layers(cfg, with_ci = with_ci, mde_hr = mde_hr, jitter = jitter) +
    ggplot2::facet_grid(
      rows = ggplot2::vars({{ group }}),
      scales = "free_y", space = "free_y", switch = "y",
      labeller = facet_labeller_for(group_nm)
    )

  if (!is.null(colour_values)) {
    p <- p + ggplot2::scale_colour_manual(
      values = colour_values,
      labels = scale_labels_for_var(group_nm),
      guide = "none"
    )
  } else {
    p <- p + ggplot2::scale_colour_discrete(
      labels = scale_labels_for_var(group_nm),
      guide = "none"
    )
  }

  if (show_means) {
    # Vertical mid-height of each facet (based on all predictors in the panel).
    anchor <- plot_df %>%
      dplyr::group_by({{ group }}) %>%
      dplyr::summarise(
        pred_levs = list(levels(droplevels(row_label))),
        .groups = "drop"
      ) %>%
      dplyr::mutate(
        n = lengths(pred_levs),
        idx = ceiling(n / 2),
        nudge_y = (n + 1) / 2 - idx,
        row_label = factor(
          mapply(function(levs, i) levs[[i]], pred_levs, idx),
          levels = levels(plot_df$row_label)
        )
      ) %>%
      dplyr::select(dplyr::all_of(group_nm), row_label, nudge_y)

    mean_est <- function(df) {
      df %>%
        dplyr::group_by({{ group }}) %>%
        dplyr::summarise(
          est = if (isTRUE(cfg$log)) {
            exp(mean(log(est), na.rm = TRUE))
          } else {
            mean(est, na.rm = TRUE)
          },
          .groups = "drop"
        )
    }

    label_all <- "All predictors"
    stats_display <- paste(format_statistic_display(matched_stats), collapse = ", ")
    label_matched <- paste0("Common statistics (", stats_display, ")")

    means <- mean_est(plot_df) %>%
      dplyr::mutate(mean_type = label_all) %>%
      dplyr::left_join(anchor, by = group_nm)

    if (dual_means) {
      means_matched <- mean_est(
        dplyr::filter(plot_df, statistic_group %in% matched_stats)
      ) %>%
        dplyr::mutate(mean_type = label_matched) %>%
        dplyr::left_join(anchor, by = group_nm)
      means <- dplyr::bind_rows(means, means_matched) %>%
        dplyr::mutate(
          mean_type = factor(mean_type, levels = c(label_all, label_matched))
        )
    }

    add_mean_points <- function(p, df, nudge = 0) {
      if (nrow(df) == 0) {
        return(p)
      }
      pos <- if (nudge == 0) {
        "identity"
      } else {
        ggplot2::position_nudge(y = nudge)
      }
      if (dual_means) {
        p +
          ggplot2::geom_point(
            data = df,
            ggplot2::aes(x = est, y = row_label, fill = mean_type),
            shape = 23,
            size = 2.8,
            colour = "grey20",
            position = pos,
            inherit.aes = FALSE
          )
      } else {
        p +
          ggplot2::geom_point(
            data = df,
            ggplot2::aes(x = est, y = row_label),
            shape = 23,
            size = 2.8,
            colour = "black",
            fill = "black",
            position = pos,
            inherit.aes = FALSE
          )
      }
    }

    p <- add_mean_points(p, dplyr::filter(means, nudge_y == 0), nudge = 0)
    p <- add_mean_points(p, dplyr::filter(means, nudge_y != 0), nudge = 0.5)

    if (dual_means) {
      p <- p +
        ggplot2::scale_fill_manual(
          name = "Group mean",
          values = stats::setNames(
            c("#333333", "#E69F00"),
            c(label_all, label_matched)
          )
        ) +
        ggplot2::guides(
          colour = "none",
          fill = ggplot2::guide_legend(
            override.aes = list(shape = 23, size = 3.5, colour = "grey20")
          )
        )
    }
  }

  legend_pos <- if (dual_means) "bottom" else "none"

  p +
    theme_forest +
    ggplot2::theme(
      axis.text.y       = ggplot2::element_text(size = 5),
      strip.placement   = "outside",
      strip.text.y.left = ggplot2::element_text(angle = 0, hjust = 1),
      panel.spacing.y   = grid::unit(2, "pt"),
      legend.position   = legend_pos,
      legend.title      = ggplot2::element_text(size = 9),
      legend.text       = ggplot2::element_text(size = 8)
    ) +
    ggplot2::scale_y_discrete(expand = ggplot2::expansion(add = 0.6)) +
    ggplot2::labs(title = paste0(title_prefix, cfg$short, " by ", group_title))
}

#' Ranking plot: one point per common statistic or family + mean marker.
#' Whiskers are intentionally omitted (dispersion is not a CI).
plot_matched_ranking <- function(
    data,
    cfg,
    group,
    outcome_label = "",
    mde_hr = NULL,
    matched_stats = COMMON_STATS
) {
  group_quo <- rlang::enquo(group)
  group_nm <- rlang::as_name(group_quo)
  group_title <- group_var_label(group_nm)
  title_prefix <- if (nzchar(outcome_label)) paste0(outcome_label, ": ") else ""
  group_fmt <- if (identical(group_nm, "acc_family")) {
    format_acc_family_display
  } else {
    format_statistic_display
  }

  # Colour by the within-row dimension so points are distinguishable.
  colour_nm <- if (identical(group_nm, "acc_family")) {
    "statistic_group"
  } else if (identical(group_nm, "statistic_group")) {
    "acc_family"
  } else {
    "statistic_group"
  }
  colour_lab <- group_var_label(colour_nm)
  stats_display <- paste(format_statistic_display(matched_stats), collapse = ", ")
  subtitle_bits <- if (identical(group_nm, "acc_family")) {
    paste0(
      "Points: ", stats_display,
      "; diamond: mean across statistics"
    )
  } else {
    "Points: one per ACC family; diamond: mean across families"
  }

  matched <- data %>%
    dplyr::filter(!is.na({{ group }}), statistic_group %in% matched_stats)

  means <- matched %>%
    dplyr::group_by({{ group }}) %>%
    dplyr::summarise(
      n = dplyr::n(),
      mean_est = if (isTRUE(cfg$log)) {
        exp(mean(log(est)))
      } else {
        mean(est)
      },
      .groups = "drop"
    ) %>%
    dplyr::mutate(
      label = paste0(group_fmt(.data[[group_nm]]), " (n=", n, ")")
    )

  plot_df <- matched %>%
    dplyr::left_join(means, by = group_nm) %>%
    dplyr::mutate(
      label = forcats::fct_reorder(label, mean_est),
      colour_var = .data[[colour_nm]]
    )

  mean_df <- means %>%
    dplyr::mutate(label = factor(label, levels = levels(plot_df$label)))

  p <- ggplot2::ggplot(plot_df, ggplot2::aes(y = label)) +
    ggplot2::geom_vline(
      xintercept = cfg$ref, linetype = "dashed", colour = "grey40"
    )

  if (!is.null(mde_hr) && length(mde_hr) == 1L && is.finite(mde_hr)) {
    p <- p + ggplot2::geom_vline(
      xintercept = mde_hr, linetype = "dotted", colour = "red"
    )
  }

  p +
    ggplot2::geom_point(
      ggplot2::aes(x = est, colour = colour_var),
      position = ggplot2::position_dodge(width = 0.45),
      size = 2, alpha = 0.85
    ) +
    ggplot2::geom_point(
      data = mean_df,
      ggplot2::aes(x = mean_est),
      size = 3.5, shape = 18, colour = "grey15"
    ) +
    {
      if (isTRUE(cfg$log)) ggplot2::scale_x_log10() else NULL
    } +
    ggplot2::scale_colour_discrete(labels = scale_labels_for_var(colour_nm)) +
    ggplot2::labs(
      x = paste0(
        cfg$label,
        if (isTRUE(cfg$log)) {
          " (geometric mean marker, log scale)"
        } else {
          " (mean marker)"
        }
      ),
      y = NULL,
      colour = colour_lab,
      title = paste0(title_prefix, cfg$short, " by ", group_title),
      subtitle = subtitle_bits
    ) +
    ggplot2::theme_minimal(base_size = 11) +
    ggplot2::theme(
      panel.grid.minor   = ggplot2::element_blank(),
      panel.grid.major.y = ggplot2::element_blank(),
      legend.position    = "bottom"
    )
}
#' 
#' #' Join cause-specific HR and Fine-Gray SHR on predictor keys.
#' build_fg_cs_compare <- function(hr, fg_hr) {
#'   stopifnot(!is.null(hr), !is.null(fg_hr))
#'   dplyr::inner_join(
#'     hr %>%
#'       dplyr::select(
#'         acc_family, predictor, statistic_group,
#'         cs_hr = est, cs_lo = lo, cs_hi = hi
#'       ),
#'     fg_hr %>%
#'       dplyr::select(
#'         acc_family, predictor, statistic_group,
#'         shr = est, shr_lo = lo, shr_hi = hi
#'       ),
#'     by = c("acc_family", "predictor", "statistic_group")
#'   ) %>%
#'     dplyr::mutate(
#'       shr_over_hr = shr / cs_hr,
#'       log_diff = log(shr) - log(cs_hr)
#'     )
#' }
#' 
#' #' Log-log scatter: cause-specific HR vs Fine-Gray SHR.
#' plot_fg_vs_cs_scatter <- function(compare, outcome_label = "") {
#'   title_prefix <- if (nzchar(outcome_label)) paste0(outcome_label, ": ") else ""
#'   lims <- range(c(compare$cs_hr, compare$shr), na.rm = TRUE, finite = TRUE)
#' 
#'   ggplot2::ggplot(
#'     compare,
#'     ggplot2::aes(x = cs_hr, y = shr, colour = acc_family)
#'   ) +
#'     ggplot2::geom_abline(
#'       intercept = 0, slope = 1, linetype = "dashed", colour = "grey40"
#'     ) +
#'     ggplot2::geom_hline(
#'       yintercept = 1, linetype = "dotted", colour = "grey70"
#'     ) +
#'     ggplot2::geom_vline(
#'       xintercept = 1, linetype = "dotted", colour = "grey70"
#'     ) +
#'     ggplot2::geom_point(size = 2, alpha = 0.85) +
#'     ggplot2::scale_x_log10() +
#'     ggplot2::scale_y_log10() +
#'     ggplot2::coord_equal(xlim = lims, ylim = lims) +
#'     ggplot2::labs(
#'       x = "Cause-specific HR per SD (log scale)",
#'       y = "Fine-Gray SHR per SD (log scale)",
#'       colour = "ACC family",
#'       title = paste0(title_prefix, "Fine-Gray SHR vs cause-specific HR"),
#'       subtitle = "Dashed line: SHR = HR; points above the line are attenuated toward the null if HR < 1"
#'     ) +
#'     ggplot2::theme_minimal(base_size = 11) +
#'     ggplot2::theme(
#'       panel.grid.minor = ggplot2::element_blank(),
#'       legend.position = "bottom"
#'     )
#' }
#' 
#' #' SHR/HR ratio by group (values > 1 mean Fine-Gray closer to null when HR < 1).
#' plot_fg_attenuation <- function(compare, group, outcome_label = "") {
#'   group_lab <- rlang::as_label(rlang::enquo(group))
#'   title_prefix <- if (nzchar(outcome_label)) paste0(outcome_label, ": ") else ""
#' 
#'   ggplot2::ggplot(
#'     compare,
#'     ggplot2::aes(
#'       x = shr_over_hr,
#'       y = forcats::fct_reorder({{ group }}, shr_over_hr, .fun = median),
#'       colour = {{ group }}
#'     )
#'   ) +
#'     ggplot2::geom_vline(
#'       xintercept = 1, linetype = "dashed", colour = "grey40"
#'     ) +
#'     ggplot2::geom_point(
#'       position = ggplot2::position_jitter(height = 0.15, width = 0, seed = 1),
#'       size = 2, alpha = 0.75
#'     ) +
#'     ggplot2::stat_summary(
#'       fun = median, geom = "point", shape = 18, size = 3.5, colour = "grey15"
#'     ) +
#'     ggplot2::labs(
#'       x = "Fine-Gray SHR / cause-specific HR",
#'       y = NULL,
#'       title = paste0(title_prefix, "Fine-Gray attenuation by ", group_lab),
#'       subtitle = "Diamond: median ratio; >1 means SHR closer to 1 than CS HR when both are protective"
#'     ) +
#'     ggplot2::theme_minimal(base_size = 11) +
#'     ggplot2::theme(
#'       panel.grid.minor = ggplot2::element_blank(),
#'       panel.grid.major.y = ggplot2::element_blank(),
#'       legend.position = "none"
#'     )
#' }
#' 
#' 
#' 
#' 
#' #' Join cause-specific HR and Fine-Gray SHR on predictor keys.

#' Join cause-specific HR and Fine-Gray SHR on predictor keys.
build_fg_cs_compare <- function(df) {
  
  stopifnot(!is.null(df))
  
  required <- c(
    "model", "acc_family", "predictor", "statistic_group",
    "HR", "lower_95", "upper_95"
  )
  
  stopifnot(all(required %in% names(df)))
  
  hr <- df %>%
    dplyr::filter(model == "Cause-specific Cox") %>%
    dplyr::select(
      acc_family, predictor, statistic_group,
      cs_hr = HR,
      cs_lo = lower_95,
      cs_hi = upper_95
    )
  
  fg_hr <- df %>%
    dplyr::filter(model == "Fine-Gray") %>%
    dplyr::select(
      acc_family, predictor, statistic_group,
      shr = HR,
      shr_lo = lower_95,
      shr_hi = upper_95
    )
  
  out <- dplyr::inner_join(
    hr,
    fg_hr,
    by = c("acc_family", "predictor", "statistic_group")
  )
  
  stopifnot(nrow(out) > 0)
  
  out %>%
    dplyr::mutate(
      shr_over_hr = shr / cs_hr,
      log_diff = log(shr) - log(cs_hr)
    )
}


#' Log-log scatter: cause-specific HR vs Fine-Gray SHR.
plot_fg_vs_cs_scatter <- function(compare, outcome_label = "") {

  title_prefix <- if (nzchar(outcome_label)) paste0(outcome_label, ": ") else ""

  lims <- range(
    c(compare$cs_hr, compare$shr),
    na.rm = TRUE,
    finite = TRUE
  )

  ggplot2::ggplot(
    compare,
    ggplot2::aes(x = cs_hr, y = shr, colour = acc_family)
  ) +
    ggplot2::geom_abline(
      intercept = 0, slope = 1,
      linetype = "dashed", colour = "grey40"
    ) +
    ggplot2::geom_hline(
      yintercept = 1, linetype = "dotted", colour = "grey70"
    ) +
    ggplot2::geom_vline(
      xintercept = 1, linetype = "dotted", colour = "grey70"
    ) +
    ggplot2::geom_point(size = 2, alpha = 0.85) +
    ggplot2::scale_x_log10() +
    ggplot2::scale_y_log10() +
    ggplot2::scale_colour_discrete(labels = format_acc_family_display) +
    ggplot2::coord_equal(xlim = lims, ylim = lims) +
    ggplot2::labs(
      x = "Cause-specific HR per SD (log scale)",
      y = "Fine-Gray SHR per SD (log scale)",
      colour = "ACC family",
      title = paste0(title_prefix, "Fine-Gray SHR vs cause-specific HR"),
      subtitle = "Dashed line: SHR = HR; points above the line indicate larger SHR"
    ) +
    ggplot2::theme_minimal(base_size = 11) +
    ggplot2::theme(
      panel.grid.minor = ggplot2::element_blank(),
      legend.position = "bottom"
    )
}


#' SHR/HR ratio by group.
plot_fg_attenuation <- function(compare, group, outcome_label = "") {

  group_quo <- rlang::enquo(group)
  group_nm <- rlang::as_name(group_quo)
  group_title <- group_var_label(group_nm)
  title_prefix <- if (nzchar(outcome_label)) paste0(outcome_label, ": ") else ""

  ggplot2::ggplot(
    compare,
    ggplot2::aes(
      x = shr_over_hr,
      y = forcats::fct_reorder({{ group }}, shr_over_hr, .fun = median),
      colour = {{ group }}
    )
  ) +
    ggplot2::geom_vline(
      xintercept = 1, linetype = "dashed", colour = "grey40"
    ) +
    ggplot2::geom_point(
      position = ggplot2::position_jitter(
        height = 0.15, width = 0, seed = 1
      ),
      size = 2, alpha = 0.75
    ) +
    ggplot2::stat_summary(
      fun = median, geom = "point",
      shape = 18, size = 3.5, colour = "grey15"
    ) +
    ggplot2::scale_y_discrete(labels = scale_labels_for_var(group_nm)) +
    ggplot2::scale_colour_discrete(
      labels = scale_labels_for_var(group_nm),
      guide = "none"
    ) +
    ggplot2::labs(
      x = "Fine-Gray SHR / cause-specific HR",
      y = NULL,
      title = paste0(title_prefix, "Fine-Gray attenuation by ", group_title),
      subtitle = "Diamond: median ratio; >1 means SHR closer to 1 than CS HR when both are protective"
    ) +
    ggplot2::theme_minimal(base_size = 11) +
    ggplot2::theme(
      panel.grid.minor = ggplot2::element_blank(),
      panel.grid.major.y = ggplot2::element_blank(),
      legend.position = "none"
    )
}
