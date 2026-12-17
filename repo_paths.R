# Repository path constants for NHANES accelerometry analyses.
# Source from any Rmd, e.g. source(file.path(dirname(knitr::current_input(dir = TRUE)), "..", "repo_paths.R"))

.repo_paths_this_file <- function() {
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
    "Could not locate repo_paths.R when sourcing. ",
    "Use source() with a path to repo_paths.R at the repository root."
  )
}

repo_root <- normalizePath(dirname(.repo_paths_this_file()), winslash = "/", mustWork = TRUE)

data_dir <- file.path(repo_root, "data")
metadata_dir <- file.path(repo_root, "feature_extraction", "metadata")
physionet_feature_dir <- file.path(repo_root, "feature_extraction", "timeseries_features")
physionet_data_dir <- file.path(repo_root, "feature_extraction", "physionet-data")
raw_feature_dir <- file.path(repo_root, "feature_extraction", "raw_acc_features", "output")
reliability_data_dir <- file.path(repo_root, "feature_extraction", "reliability", "data")
results_dir_acm <- file.path(repo_root, "survival", "acm", "results")
results_dir_cv <- file.path(repo_root, "survival", "cv", "results")
survival_acm_dir <- file.path(repo_root, "survival", "acm")
survival_cv_dir <- file.path(repo_root, "survival", "cv")