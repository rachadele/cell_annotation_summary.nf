#!/usr/bin/env Rscript
# Per-cell-type figure (manuscript Figure 3), human and mouse together.
#
#   A  per-cell-type F1 in each human query study, one column block per classifier,
#      with two row annotations: cell type family (colour, as Figures 4 and S1) and
#      the median number of author-labelled cells of the type per sample (log scale)
#   B  the same for mouse
#
# The F1 vs support Spearman correlations quoted in the Results are still computed
# (f1_vs_support_spearman.tsv, f1_vs_support_points.tsv) at the production setting of
# each organism, but are no longer drawn as a scatter panel.
#
# Inputs are evaluation_summary.nf run directories (the gap_false level that
# holds aggregated_results/files/label_results.tsv.gz). Cutoff 0, subclass key,
# labels with support > 0. Cell types absent from a reference have NaN F1 and
# are dropped (the aggregated label results already exclude them; any that
# remain are counted and removed).
#
# Heatmap cells: mean F1 over references and reference sizes per sample, then
# mean over samples in a study (same rule as the earlier per-study heatmaps).
#
# Run from the repo root:
#   Rscript bin/standalone/plot_celltype_figure.R \
#     --hs_dir 2024-07-01/homo_sapiens_three_classifier_cmc_only/100/dataset_id/SCT/gap_false \
#     --mm_dir 2024-07-01/mus_musculus_census_map_fixes_treatment_fix/100/dataset_id/SCT/gap_false \
#     --outdir combined_orgs/cmc_only_treatment_fix
#
# Outputs (outdir): celltype_figure.png, celltype_by_study_f1.tsv,
# f1_vs_support_points.tsv, f1_vs_support_spearman.tsv,
# manifest_celltype_figure.json.

suppressPackageStartupMessages({
  library(argparse)
  library(data.table)
  library(ggplot2)
  library(patchwork)
  library(jsonlite)
  library(digest)
})

p <- ArgumentParser(description = "Per-cell-type F1 by study and F1 vs support")
p$add_argument("--hs_dir", required = TRUE)
p$add_argument("--mm_dir", required = TRUE)
p$add_argument("--hs_map", default = NULL,
               help = "Human census map (subclass/class/family columns). Default: the census_map_human*.tsv next to the run, else assets/census_map_human.tsv")
p$add_argument("--mm_map", default = "assets/census_map_mouse_author.tsv")
p$add_argument("--hs_method", default = "scvi_rf")
p$add_argument("--mm_method", default = "scvi_knn")
p$add_argument("--hs_subsample_ref", type = "integer", default = 500L)
p$add_argument("--mm_subsample_ref", type = "integer", default = 100L)
p$add_argument("--reference", default = "whole cortex")
p$add_argument("--key", default = "subclass")
p$add_argument("--outdir", default = "combined_orgs/celltype_figure")
p$add_argument("--prefix", default = "celltype_figure")
a <- p$parse_args()
dir.create(a$outdir, recursive = TRUE, showWarnings = FALSE)

METHODS      <- c(scvi_rf = "scVI RF", scvi_knn = "scVI kNN", seurat = "Seurat")
ORG_SHAPES   <- c(Human = 16, Mouse = 17)
ORG_LINES    <- c(Human = "solid", Mouse = "22")
FAMILY_GROUP <- c(Microglia = "Immune", `CNS macrophage` = "Immune", Leukocyte = "Immune")
# Family colours from the shared manuscript palette (level "family"); "Other" (labels
# with no family in the census map) stays light grey
SCRIPT_DIR <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
source(file.path(SCRIPT_DIR, "..", "paths_config.R"))
PALETTE_TSV  <- file.path(path_cfg("WORKSPACE"), "benchmark-post-hoc", "manuscript_palette.tsv")
.pal         <- read.delim(PALETTE_TSV, comment.char = "")
.pal         <- .pal[.pal$level == "family", ]
FAMILY_COLS  <- c(setNames(.pal$hex, .pal$label), Other = "#D9D9D9")
PT <- list(text = 10, title = 12, tag = 14)

label_file <- function(d) file.path(d, "aggregated_results/files/label_results.tsv.gz")
hs_map <- a$hs_map
if (is.null(hs_map)) {
  cand <- Sys.glob(file.path(a$hs_dir, "../../../../census_map_human*.tsv"))
  hs_map <- if (length(cand)) normalizePath(cand[1]) else "assets/census_map_human.tsv"
}

# label -> family, from every level of the census map
family_map <- function(path) {
  m <- fread(path)
  fam <- unique(rbind(m[, .(label = subclass, family)], m[, .(label = class, family)],
                      m[, .(label = family, family)]))
  fam <- fam[!duplicated(label)]
  fam[, family := fifelse(family %in% names(FAMILY_GROUP), FAMILY_GROUP[family], family)]
  fam
}

load_org <- function(dir, org, map) {
  x <- fread(label_file(dir),
             select = c("query", "study", "reference", "label", "f1_score", "support",
                        "ref_support", "key", "cutoff", "method", "subsample_ref"))
  x <- x[cutoff == 0 & key == a$key & support > 0]
  n_nan <- x[is.na(f1_score), .N]
  x <- x[!is.na(f1_score)]
  x <- merge(x, family_map(map), by = "label", all.x = TRUE)
  x[is.na(family), family := "Other"]
  x[, organism := org]
  list(data = x, n_nan = n_nan)
}

hs <- load_org(a$hs_dir, "Human", hs_map)
mm <- load_org(a$mm_dir, "Mouse", a$mm_map)
all <- rbind(hs$data, mm$data)

# -- Heatmap data ------------------------------------------------------------
hm <- all[, .(f1 = mean(f1_score)), by = .(organism, method, study, query, label)][
  , .(f1 = mean(f1), n_samples = .N), by = .(organism, method, study, label)]
ct_order <- hm[, .(m = mean(f1)), by = .(organism, label)]
fwrite(hm[order(organism, method, study, label)],
       file.path(a$outdir, "celltype_by_study_f1.tsv"), sep = "\t")

# median author-labelled cells of each type per sample (support does not depend on
# method, reference or reference size, so one value per sample and label)
sup <- unique(all[, .(organism, query, label, family, support)])[
  , .(med_support = median(support), n_samples = .N), by = .(organism, label, family)]
fwrite(sup[order(organism, label)], file.path(a$outdir, "celltype_median_support.tsv"), sep = "\t")

heatmap_panel <- function(org, legend = TRUE) {
  d <- hm[organism == org]
  ord <- ct_order[organism == org][order(m), label]
  d[, label := factor(label, levels = ord)]
  d[, method := factor(METHODS[method], levels = METHODS)]
  ggplot(d, aes(study, label, fill = f1)) +
    geom_tile() +
    facet_grid(. ~ method) +
    scale_fill_viridis_c(limits = c(0, 1), name = "F1", breaks = c(0, 0.5, 1), labels = c("0", "0.5", "1"),
                         guide = if (legend) guide_colourbar(order = 2, direction = "horizontal",
                                                             title.position = "top",
                                                             barwidth = unit(20, "mm"),
                                                             barheight = unit(3, "mm")) else "none") +
    scale_x_discrete(expand = c(0, 0)) +
    scale_y_discrete(expand = c(0, 0)) +
    labs(x = NULL, y = NULL, title = org)
}

# row annotations, aligned with the heatmap rows: family and median cells per sample
ann_panel <- function(org, what, legend = TRUE) {
  d <- sup[organism == org]
  ord <- ct_order[organism == org][order(m), label]
  d[, label := factor(label, levels = ord)]
  d[, method := what]          # one-facet strip so the panel lines up with the heatmap strips
  g <- ggplot(d, aes(what, label)) + facet_grid(. ~ method) +
    scale_x_discrete(expand = c(0, 0)) + scale_y_discrete(expand = c(0, 0)) +
    labs(x = NULL, y = NULL)
  if (what == "Family") {
    g + geom_tile(aes(fill = family), colour = "white", linewidth = 0.3, show.legend = TRUE) +
      scale_fill_manual(values = FAMILY_COLS, limits = fam_all, name = "Family",
                        labels = function(x) sub(" glutamatergic$", "\nglutamatergic", x),  # fit beside mouse panel
                        guide = if (legend) guide_legend(order = 1, ncol = 1) else "none")
  } else {
    g + geom_tile(aes(fill = med_support)) +
      scale_fill_gradient(low = "#F2F2F2", high = "#252525", trans = "log10",
                          limits = sup_lim, breaks = c(1, 10, 100), name = "Median cells\nper sample",
                          guide = if (legend) guide_colourbar(order = 3, direction = "horizontal",
                                                              title.position = "top",
                                                              barwidth = unit(20, "mm"),
                                                              barheight = unit(3, "mm")) else "none")
  }
}
fam_all <- intersect(names(FAMILY_COLS), unique(sup$family))
sup_lim <- c(1, max(100, max(sup$med_support)))

# -- F1 vs support -----------------------------------------------------------
prod <- rbind(
  all[organism == "Human" & method == a$hs_method & subsample_ref == a$hs_subsample_ref &
        reference == a$reference],
  all[organism == "Mouse" & method == a$mm_method & subsample_ref == a$mm_subsample_ref &
        reference == a$reference])
prod[, lsup := log10(support)]
fwrite(prod[, .(organism, method, subsample_ref, reference, study, query, label, family,
                support, ref_support, f1_score)],
       file.path(a$outdir, "f1_vs_support_points.tsv"), sep = "\t")

med <- prod[, .(f1 = median(f1_score), lsup = median(lsup), ref_support = median(ref_support),
                n = .N), by = .(organism, label, family)]
sp <- function(x, y) {
  if (length(unique(x)) < 2 || length(unique(y)) < 2) return(list(rho = NA_real_, p = NA_real_))
  t <- suppressWarnings(cor.test(x, y, method = "spearman", exact = FALSE))
  list(rho = unname(t$estimate), p = t$p.value)
}

# Spearman for every classifier at each organism's production reference and size
rho_rows <- list()
for (org in c("Human", "Mouse")) {
  sref <- if (org == "Human") a$hs_subsample_ref else a$mm_subsample_ref
  prod_m <- if (org == "Human") a$hs_method else a$mm_method
  for (m in names(METHODS)) {
    d <- all[organism == org & method == m & subsample_ref == sref & reference == a$reference]
    dm <- d[, .(f1 = median(f1_score), sup = median(support), rs = median(ref_support)), by = label]
    for (what in c("support", "ref_support")) {
      pts <- sp(d[[what]], d$f1_score)
      mds <- sp(if (what == "support") dm$sup else dm$rs, dm$f1)
      rho_rows[[length(rho_rows) + 1]] <- data.table(
        organism = org, method = m, production = m == prod_m, subsample_ref = sref,
        reference = a$reference, predictor = what,
        n_points = nrow(d), rho_points = pts$rho, p_points = pts$p,
        n_celltypes = nrow(dm), rho_medians = mds$rho, p_medians = mds$p,
        n_ref_support_values = uniqueN(d$ref_support))
    }
  }
}
rho <- rbindlist(rho_rows)
fwrite(rho, file.path(a$outdir, "f1_vs_support_spearman.tsv"), sep = "\t")
print(rho[, .(organism, method, predictor, n_points, rho_points = round(rho_points, 3),
              n_celltypes, rho_medians = round(rho_medians, 3), p_medians = signif(p_medians, 2))])

# -- Assemble ----------------------------------------------------------------
base <- theme_bw(base_size = PT$text) +
  theme(panel.grid = element_blank(),
        axis.text = element_text(size = PT$text, colour = "black"),
        axis.title = element_text(size = PT$title),
        strip.text = element_text(size = PT$text, face = "bold"),
        strip.background = element_rect(fill = "grey92", colour = NA),
        plot.title = element_text(size = PT$title, face = "bold", hjust = 0),
        legend.text = element_text(size = PT$text),
        legend.title = element_text(size = PT$text, face = "bold"),
        plot.tag = element_text(size = PT$tag, face = "bold"),
        plot.margin = margin(2, 3, 2, 3))
hm_theme <- theme(axis.text.x = element_text(angle = 90, hjust = 1, vjust = 0.5),
                  panel.spacing.x = unit(1, "mm"),
                  legend.key.height = unit(5, "mm"), legend.key.width = unit(3, "mm"))

hm_y_off <- theme(axis.text.y = element_blank(), axis.ticks.y = element_blank())
ann_theme <- theme(axis.text.x = element_text(angle = 90, hjust = 1, vjust = 0.5),
                   strip.text = element_text(colour = NA), strip.background = element_blank(),
                   panel.border = element_blank(), axis.ticks.x = element_blank(),
                   plot.margin = margin(2, 0.5, 2, 0.5))
row_of <- function(org, tag, legend) {
  list(ann_panel(org, "Family", legend) + labs(tag = tag) + base + ann_theme,
       ann_panel(org, "Cells", legend) + base + ann_theme + hm_y_off,
       heatmap_panel(org, legend) + base + hm_theme + hm_y_off)
}
ra <- row_of("Human", "A", TRUE); rb <- row_of("Mouse", "B", FALSE)
n_col <- hm[, .(n = uniqueN(study)), by = organism]
n_row <- hm[, .(n = uniqueN(label)), by = organism]
nh <- n_col[organism == "Human", n]; nm <- n_col[organism == "Mouse", n]
design <- c(area(1, 1), area(1, 2), area(1, 3, 1, 4), area(2, 1), area(2, 2), area(2, 3), area(2, 4))
fig <- ra[[1]] + ra[[2]] + ra[[3]] + rb[[1]] + rb[[2]] + rb[[3]] + guide_area() +
  plot_layout(design = design, guides = "collect",
              widths = c(1, 1, 0.85 * 3 * nm, 3 * nh - 0.85 * 3 * nm),  # mouse tiles 85% wide: room for legends
              heights = n_row[match(c("Human", "Mouse"), organism), n]) &
  theme(legend.position = "right", legend.box = "vertical", legend.box.just = "left",
        legend.justification = c(0, 1), legend.key.size = unit(3.4, "mm"),
        legend.text = element_text(size = PT$text, margin = margin(l = 1.2, unit = "mm")),
        legend.spacing.y = unit(2, "mm"), legend.margin = margin(0, 0, 0, 3.5, unit = "mm"))
png_path <- file.path(a$outdir, paste0(a$prefix, ".png"))
ggsave(png_path, fig, width = 183 / 25.4, height = 9.4, dpi = 600, bg = "white")

inputs <- c(label_file(a$hs_dir), label_file(a$mm_dir), hs_map, a$mm_map, PALETTE_TSV)
write_json(list(
  script = "bin/standalone/plot_celltype_figure.R",
  git_commit = tryCatch(system("git rev-parse HEAD", intern = TRUE), error = function(e) NA),
  run_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%S%z"),
  data_version = "census 2024-07-01",
  settings = a,
  excluded_nan_f1 = list(Human = hs$n_nan, Mouse = mm$n_nan),
  inputs = setNames(lapply(inputs, function(f) list(sha256 = digest(file = f, algo = "sha256"),
                                                    mtime = format(file.mtime(f)))), inputs),
  outputs = list(png = png_path)
), file.path(a$outdir, paste0("manifest_", a$prefix, ".json")), auto_unbox = TRUE, pretty = TRUE)
message("Wrote ", png_path)
