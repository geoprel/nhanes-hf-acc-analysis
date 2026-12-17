# NCHS ucod_leading codes treated as cardiovascular mortality
UCOD_HEART_DISEASE   <- 1L
UCOD_CEREBROVASCULAR <- 5L
UCOD_CV <- c(UCOD_HEART_DISEASE, UCOD_CEREBROVASCULAR)


code_acm_five_year <- function(mortality) {
  # Harper-style 5-year all-cause mortality (ACM cross-check).
  out <- mortality
  
  has_fu <- !is.na(out$permth_exm)
  death_5y <- out$mortstat %in% 1 & has_fu & out$permth_exm <= 60
  admin <- has_fu & out$permth_exm > 60
  
  five_year <- rep(NA_real_, nrow(out))
  five_year[death_5y] <- 1
  five_year[admin]    <- 0
  
  out$five_year_mortality <- five_year
  out$followup_60 <- pmin(out$permth_exm, 60)  # NA stays NA, like np.minimum
  out
}

cv_outcome_columns <- function(coded) {
  # Slim SEQN-level outcome table for merges.
  cols <- c(
    "SEQN",
    "followup_60",
    "status_cr",
    "event_cs",
    "five_year_mortality",
    "permth_exm",
    "mortstat",
    "ucod_leading",
    "drop_missing_cod",
    "drop_harper_short_fu"
  )
  present <- intersect(cols, names(coded))  # keeps the order of cols
  coded[, present, drop = FALSE]
}


code_cv_outcomes <- function(mortality) {
  # Add followup_60, status_cr, event_cs, and ACM five_year_mortality.
  #
  # Rows that must be dropped from the CV analysis sample have status_cr / event_cs
  # as NA (Harper incomplete survivors; 5-year deaths with missing COD).
  
  required <- c("SEQN", "mortstat", "permth_exm", "ucod_leading")
  missing_cols <- setdiff(required, names(mortality))
  if (length(missing_cols) > 0) {
    stop("mortality frame missing columns: ",
         paste(sort(missing_cols), collapse = ", "))
  }
  
  out <- code_acm_five_year(mortality)
  
  # Guard against NA so every flag is strictly TRUE/FALSE, as in pandas
  has_fu   <- !is.na(out$permth_exm)
  died     <- out$mortstat %in% 1          # NA -> FALSE
  
  admin       <- has_fu & out$permth_exm > 60
  death_5y    <- has_fu & died & out$permth_exm <= 60
  cod_ok      <- !is.na(out$ucod_leading)
  is_cv       <- death_5y & cod_ok & out$ucod_leading %in% UCOD_CV
  is_non_cv   <- death_5y & cod_ok & !(out$ucod_leading %in% UCOD_CV)
  missing_cod <- death_5y & !cod_ok
  harper_drop <- has_fu & !died & out$permth_exm <= 60
  
  status <- rep(NA_real_, nrow(out))
  status[admin]     <- 0
  status[is_cv]     <- 1
  status[is_non_cv] <- 2
  # missing_cod and harper_drop remain NA
  
  out$status_cr            <- status
  out$event_cs             <- as.numeric(status == 1)  # NA stays NA
  out$drop_missing_cod     <- missing_cod
  out$drop_harper_short_fu <- harper_drop
  out
}