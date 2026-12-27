# Shared missingness ICC and signed bias ratio pipeline for reliability plotter + tables.
# Expects tidyverse, stringr, purrr, tibble, and ICC to be loaded.

.reliability_helpers_this_file <- function() {
  for (i in rev(seq_along(sys.frames()))) {
    ofile <- sys.frames()[[i]]$ofile
    if (!is.null(ofile)) {
      return(ofile)
    }
  }
  rsrc <- Sys.getenv("R_SCRIPT_SOURCE", unset = "")
  if (nzchar(rsrc)) {
    return(rsrc)
  }
  stop(
    "Could not locate reliability_results_helpers.R when sourcing. ",
    "Use source() with a path to this file."
  )
}

.reliability_helpers_dir <- normalizePath(
  dirname(.reliability_helpers_this_file()),
  winslash = "/",
  mustWork = TRUE
)
source(file.path(.reliability_helpers_dir, "..", "repo_paths.R"))

missing_df <- read.csv(file.path(reliability_data_dir, "missingness_acc_data.csv")) %>%
  mutate(SEQN = as.factor(SEQN))

wear_suffixes <- c("10h", "16h", "20h")
min_bias_n <- 30

# --- bias ratios: (sim - valid) / valid --------------------------------------
for (suffix in wear_suffixes) {
  sim_cols <- names(missing_df)[grepl(paste0("_", suffix, "$"), names(missing_df))]
  sim_cols <- sim_cols[!grepl("^n_valid_wear_minutes", sim_cols)]

  for (sim_col in sim_cols) {
    valid_col <- sub(paste0("_", suffix, "$"), "_valid", sim_col)
    if (valid_col %in% names(missing_df)) {
      bias_col <- paste0(sim_col, "_bias_ratio")
      missing_df[[bias_col]] <- (missing_df[[sim_col]] - missing_df[[valid_col]]) /
        missing_df[[valid_col]]
    }
  }
}

# --- metric metadata from column / stem names --------------------------------
family_from_stem <- function(stem) {
  dplyr::case_when(
    grepl("rfsteps|steps_rf",   stem) ~ "rfsteps",
    grepl("sslsteps|steps_ssl", stem) ~ "sslsteps",
    grepl("mims", stem) ~ "mims",
    grepl("enmo", stem) ~ "enmo",
    grepl("mad", stem) ~ "mad",
    grepl("svm", stem) ~ "svm",
    grepl("ac", stem) ~ "ac",
    TRUE ~ NA_character_
  )
}

statistic_from_stem <- function(stem) {
  dplyr::case_when(
    grepl("^daily_", stem) ~ "mean",
    grepl("^peak_30_min_", stem) ~ "peak30",
    grepl("^max_", stem) ~ "max",
    grepl("^p100$", stem) | grepl("^p100_", stem) ~ "max",
    grepl("^p[0-9]+", stem) ~ str_extract(stem, "^p[0-9]+"),
    TRUE ~ NA_character_
  )
}

annotate_metrics <- function(df) {
  df %>%
    mutate(
      acc_family = family_from_stem(stem),
      statistic_group = statistic_from_stem(stem),
      predictor = stem
    ) %>%
    filter(!is.na(acc_family), !is.na(statistic_group))
}

# --- ICC helper --------------------------------------------------------------
compute_iccs <- function(data, vars, id_var = "SEQN") {
  map_dfr(vars, function(v) {
    res <- tryCatch(
      ICCest(x = data[[id_var]], y = data[[v]], data = data),
      error = function(e) {
        warning(sprintf("ICCest failed for '%s': %s", v, conditionMessage(e)))
        NULL
      }
    )
    if (is.null(res)) return(NULL)
    tibble(
      variable = v,
      est = res$ICC,
      lo = res$LowerCI,
      hi = res$UpperCI,
      N = res$N,
      k = res$k
    )
  })
}

# --- missingness ICC by wear threshold ---------------------------------------
missingness_icc <- map_dfr(wear_suffixes, function(suffix) {
  cols <- names(missing_df)[grepl(paste0("_", suffix, "$"), names(missing_df))]
  cols <- cols[!grepl("^n_valid_wear_minutes", cols)]
  cols <- cols[!grepl("_bias_ratio$", cols)]

  compute_iccs(missing_df, cols) %>%
    mutate(
      stem = sub(paste0("_", suffix, "$"), "", variable),
      outcome = "missingness_icc",
      wear = suffix
    ) %>%
    annotate_metrics()
})

# --- bias summary: person-day -> person mean -> mean ± 95% CI across people --
bias_cols <- names(missing_df)[grepl("_bias_ratio$", names(missing_df))]

bias_long <- missing_df %>%
  select(SEQN, all_of(bias_cols)) %>%
  pivot_longer(-SEQN, names_to = "variable", values_to = "bias") %>%
  mutate(
    wear = str_extract(variable, "(10h|16h|20h)(?=_bias_ratio$)"),
    stem = variable %>%
      str_remove("_bias_ratio$") %>%
      str_remove("_(10h|16h|20h)$")
  ) %>%
  filter(bias < 1000000 & bias > (-1000000)) %>%
  annotate_metrics()

bias_person <- bias_long %>%
  group_by(SEQN, predictor, stem, acc_family, statistic_group, wear) %>%
  summarise(mean_bias = mean(bias), .groups = "drop")

bias_summary <- bias_person %>%
  group_by(predictor, stem, acc_family, statistic_group, wear) %>%
  summarise(
    n = n(),
    est = mean(mean_bias),
    se = sd(mean_bias) / sqrt(n),
    lo = est - qt(0.975, df = pmax(n - 1, 1)) * se,
    hi = est + qt(0.975, df = pmax(n - 1, 1)) * se,
    .groups = "drop"
  ) %>%
  filter(n >= min_bias_n) %>%
  mutate(outcome = "bias_ratio")
