# Joint size models refitted without the largest families, for scripts/42_joint_size_influence.py.
#
# Usage: Rscript scripts/42_joint_size_influence.R <settings.json>
#
# Script 19's main joint specification (no by-family size slopes):
#   f1 ~ log_homologs * size + vienna_f1 + log_length + dataset + (1 + log_homologs | family) + (1 | seq_id)
# fitted on all test sequences, without each listed family, and without all of them together. Data are
# centred after the families are removed, as script 19 centres on the fitted data. No permutation check.

suppressPackageStartupMessages(library(jsonlite))
s42 <- fromJSON(commandArgs(trailingOnly = TRUE)[1])
settings <- fromJSON(s42$analysis_settings)   # script 19's settings: table_dir, log10_parameters
source(s42$fit_models)                        # script 19's functions; its fitting loop does not run when sourced

joint_without <- function(keys, drop) {
  d <- set_contrasts(do.call(rbind, lapply(keys, read_table)))
  n_all <- nrow(d)
  d <- set_contrasts(d[!d$family %in% drop, ])
  d$size <- unlist(settings$log10_parameters[d$model])
  d <- centre(d, c(COVARIATES, "size"))
  fit <- fit_with_fallback("f1_primary ~ log_homologs * size + vienna_f1 + log_length + dataset", d,
                           extra = "+ (1 | seq_id)")
  c(list(dropped = drop, share_of_rows_dropped = 1 - nrow(d) / n_all),
    summarise_fit(fit, d, c("log_homologs", "size", "log_homologs:size")))
}

results <- list()
for (name in names(settings$joint_models)) {
  keys <- settings$joint_models[[name]]
  if (length(keys) < 2) next
  message("joint ", name)
  fits <- list(all_families = joint_without(keys, character(0)))
  for (f in s42$families) fits[[paste0("without_", f)]] <- joint_without(keys, f)
  fits$without_all_listed <- joint_without(keys, s42$families)
  results[[name]] <- fits
}
write(toJSON(results, auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null", na = "null"), s42$out)
