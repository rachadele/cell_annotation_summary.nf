#!/usr/bin/env Rscript
# Generalizes bin/prototype_binomial_glmm_regularized_v2.R (recall) and
# bin/prototype_binomial_glmm_precision.R (precision) across every (label,
# level) combination in the mouse aggregated/cutoff=0/subsample_ref=100
# slice, then applies Benjamini-Hochberg FDR correction across the full set
# of pairwise classifier contrasts (not just within one cell type's model).
#
# Model: cbind(successes, failures) ~ method + (1|study), fit via
# blme::bglmer with fixef.prior=normal(sd=2.5) and, for recall,
# cov.prior=invgamma(shape=10, scale=0.25, posterior.scale="sd") -- the prior
# combination that fixed both the fixed-effect separation (kNN's near-zero
# Microglia recall) and the study-random-effect blowup in the prototype
# scripts. For precision, any method with zero total predicted_support for a
# given label is excluded from that label's precision model entirely (not a
# separation problem to regularize -- precision is mathematically undefined
# with zero predictions).
#
# Every attempted (label, level, metric) combination appears in the output,
# either with real pairwise contrasts or an explicit status/reason for
# exclusion or fit failure -- nothing is silently dropped.
#
# Run: /home/rschwartz/anaconda3/envs/r4.3/bin/Rscript bin/run_glmm_all_celltypes.R

suppressMessages({
  library(dplyr)
  library(readr)
  library(tidyr)
  library(blme)
  library(emmeans)
})

RESULTS <- "2024-07-01/mus_musculus_three_classifier/100/dataset_id/SCT/gap_false/aggregated_results/files/label_results.tsv.gz"
REFERENCE <- "aggregated"
CUTOFF <- 0.0
SUBSAMPLE_REF <- 100
LEVELS <- c("subclass", "class", "family")
OUT_CSV <- "bin/glmm_all_celltypes_results.csv"

message("Reading ", RESULTS)
df <- read_tsv(RESULTS, show_col_types = FALSE)

base <- df %>%
  filter(reference == REFERENCE, cutoff == CUTOFF, subsample_ref == SUBSAMPLE_REF,
         key %in% LEVELS) %>%
  mutate(tp = round(recall * support), fn = support - tp, fp = predicted_support - tp)

combos <- base %>% distinct(key, label) %>% arrange(key, label)
message("Found ", nrow(combos), " (label, level) combinations across ", paste(LEVELS, collapse=", "))

# One row per attempted pairwise contrast; also one row per (label,level,metric)
# that never produced a fittable model at all (status row, contrast=NA).
results <- list()
add_status <- function(label, key, metric, status) {
  results[[length(results) + 1]] <<- tibble(
    label = label, level = key, metric = metric, comparison = NA_character_,
    odds_ratio = NA_real_, ci_low = NA_real_, ci_high = NA_real_,
    raw_p = NA_real_, status = status
  )
}
add_contrasts <- function(label, key, metric, emm, status) {
  s <- as.data.frame(summary(pairs(emm)))
  ci <- as.data.frame(confint(pairs(emm)))
  # column giving the point estimate on the response (ratio) scale is
  # "odds.ratio" for binomial links via emmeans' regrid-on-response behavior
  est_col <- intersect(c("odds.ratio", "ratio"), names(s))[1]
  ci_est_col <- intersect(c("odds.ratio", "ratio"), names(ci))[1]
  for (i in seq_len(nrow(s))) {
    results[[length(results) + 1]] <<- tibble(
      label = label, level = key, metric = metric,
      comparison = as.character(s$contrast[i]),
      odds_ratio = s[[est_col]][i],
      ci_low = ci[[intersect(c("asymp.LCL","lower.CL"), names(ci))[1]]][i],
      ci_high = ci[[intersect(c("asymp.UCL","upper.CL"), names(ci))[1]]][i],
      raw_p = s$p.value[i],
      status = status
    )
  }
}

fit_recall <- function(label, key) {
  d <- base %>% filter(key == !!key, label == !!label, support > 0)
  methods_present <- unique(d$method)
  if (length(methods_present) < 2) { add_status(label, key, "recall", "too_few_methods_with_data"); return(invisible()) }
  if (length(unique(d$study)) < 2) { add_status(label, key, "recall", "too_few_studies_for_random_effect"); return(invisible()) }
  m <- tryCatch(
    bglmer(cbind(tp, fn) ~ method + (1 | study), data = d, family = binomial(),
           fixef.prior = normal(sd = 2.5),
           cov.prior = invgamma(shape = 10, scale = 0.25, posterior.scale = "sd")),
    error = function(e) e, warning = function(w) w
  )
  if (inherits(m, "error")) { add_status(label, key, "recall", paste0("fit_error: ", conditionMessage(m))); return(invisible()) }
  emm <- tryCatch(emmeans(m, ~ method, type = "response"), error = function(e) e)
  if (inherits(emm, "error")) { add_status(label, key, "recall", paste0("emmeans_error: ", conditionMessage(emm))); return(invisible()) }
  ct <- tryCatch(add_contrasts(label, key, "recall", emm, "ok"), error = function(e) {
    add_status(label, key, "recall", paste0("contrast_extraction_error: ", conditionMessage(e)))
  })
}

fit_precision <- function(label, key) {
  d_all <- base %>% filter(key == !!key, label == !!label)
  totals <- d_all %>% group_by(method) %>% summarise(total_pred = sum(predicted_support), .groups = "drop")
  usable_methods <- totals$method[totals$total_pred > 0]
  excluded <- setdiff(unique(d_all$method), usable_methods)
  if (length(excluded) > 0) {
    message("  [", label, " / ", key, " / precision] excluding (zero predictions): ", paste(excluded, collapse=", "))
  }
  if (length(usable_methods) < 2) {
    add_status(label, key, "precision",
               paste0("too_few_methods_with_predictions (usable: ", paste(usable_methods, collapse=","), ")"))
    return(invisible())
  }
  d <- d_all %>% filter(method %in% usable_methods, predicted_support > 0)
  status_note <- if (length(excluded) > 0) paste0("ok (excluded: ", paste(excluded, collapse=","), ")") else "ok"
  enough_studies <- length(unique(d$study)) >= 2

  # blme's prior args use non-standard (delayed) evaluation -- they must
  # appear literally, inline, at each bglmer() call site, not via a wrapper
  # (see prototype_binomial_glmm_regularized_v2.R header comment). Hence
  # three separate literal attempts instead of a parameterized helper.
  m <- if (enough_studies) {
    tryCatch(
      bglmer(cbind(tp, fp) ~ method + (1 | study), data = d, family = binomial(),
             fixef.prior = normal(sd = 2.5)),
      error = function(e) e)
  } else structure(list(), class = "error")

  if (inherits(m, "error") && enough_studies) {
    m <- tryCatch(
      bglmer(cbind(tp, fp) ~ method + (1 | study), data = d, family = binomial(),
             fixef.prior = normal(sd = 2.5),
             cov.prior = invgamma(shape = 10, scale = 0.25, posterior.scale = "sd")),
      error = function(e) e)
  }
  if (inherits(m, "error")) {
    m <- tryCatch(bglmer(cbind(tp, fp) ~ method, data = d, family = binomial(),
                          fixef.prior = normal(sd = 2.5)),
                  error = function(e) e)
    status_note <- paste0(status_note, "; no_random_effect_fallback")
  }
  if (inherits(m, "error")) { add_status(label, key, "precision", paste0("fit_error: ", conditionMessage(m))); return(invisible()) }
  emm <- tryCatch(emmeans(m, ~ method, type = "response"), error = function(e) e)
  if (inherits(emm, "error")) { add_status(label, key, "precision", paste0("emmeans_error: ", conditionMessage(emm))); return(invisible()) }
  tryCatch(add_contrasts(label, key, "precision", emm, status_note), error = function(e) {
    add_status(label, key, "precision", paste0("contrast_extraction_error: ", conditionMessage(e)))
  })
}

for (i in seq_len(nrow(combos))) {
  lbl <- combos$label[i]; ky <- combos$key[i]
  message("[", i, "/", nrow(combos), "] ", ky, " / ", lbl)
  fit_recall(lbl, ky)
  fit_precision(lbl, ky)
}

out <- bind_rows(results)

# BH correction across every pairwise contrast p-value obtained (recall AND
# precision, all labels, all levels together -- one combined family of tests).
has_p <- !is.na(out$raw_p)
out$BH_adjusted_p <- NA_real_
out$BH_adjusted_p[has_p] <- p.adjust(out$raw_p[has_p], method = "BH")
out$significant_at_q05 <- ifelse(has_p, out$BH_adjusted_p < 0.05, NA)

write_csv(out, OUT_CSV)
message("\nWrote ", OUT_CSV, " (", nrow(out), " rows)")

n_combos_attempted <- nrow(combos) * 2  # recall + precision per (label,level)
n_with_p <- sum(has_p)
n_status_only <- sum(!has_p)
n_sig <- sum(out$significant_at_q05, na.rm = TRUE)

message("\n=== SUMMARY ===")
message("(label,level,metric) combinations attempted: ", n_combos_attempted)
message("Pairwise contrasts obtained (rows with a p-value): ", n_with_p)
message("Failed/excluded status rows (no contrast possible): ", n_status_only)
message("Significant after BH correction (q<0.05): ", n_sig)

message("\nFailure/exclusion reasons (status column, contrast=NA rows):")
print(out %>% filter(is.na(comparison)) %>% count(metric, status) %>% arrange(metric, desc(n)))

message("\nSignificant results (q<0.05), sorted by adjusted p:")
print(out %>% filter(significant_at_q05) %>% arrange(BH_adjusted_p) %>%
        select(label, level, metric, comparison, odds_ratio, raw_p, BH_adjusted_p))

message("\nDone.")
