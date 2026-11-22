# The main per-model fit with the alternative head's F1, for scripts/48_alternative_head_fits.py.
#
# Usage: Rscript scripts/48_alternative_head_fits.R <settings.json>
#
# Script 19's main model, on the sequences script 19 fits (analysis.max_length applied), centred the same way:
#   f1 ~ log_homologs + vienna_f1 + log_length + dataset + (1 + log_homologs | family)
# with f1 from the frozen head, from the alternative head (script 25), and as their difference
# (alternative minus frozen). Random effects step down as in script 19. No permutation check.

suppressPackageStartupMessages(library(jsonlite))
s48 <- fromJSON(commandArgs(trailingOnly = TRUE)[1])
settings <- fromJSON(s48$analysis_settings)   # script 19's settings: max_length
settings$table_dir <- s48$table_dir           # script 19's tables with the alternative head's F1 added
source(s48$fit_models)                        # script 19's functions; its fitting loop does not run when sourced

OUTCOMES <- c(frozen_head = "f1_primary", alternative_head = "f1_alternative_head", difference = "f1_difference")

results <- list()
for (key in s48$models) {
  message("fitting ", key)
  raw <- read_table(key)
  cap <- settings$max_length[[key]]
  if (!is.null(cap)) raw <- raw[raw$length <= cap, ]
  d <- centre(raw, COVARIATES)
  fits <- lapply(OUTCOMES, function(col)
    summarise_fit(fit_with_fallback(sprintf(FIXED, col, " + dataset"), d), d, "log_homologs"))
  results[[key]] <- c(s48$heads[[key]], list(fits = fits))
}
write(toJSON(results, auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null", na = "null"), s48$out)
