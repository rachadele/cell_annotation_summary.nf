#!/usr/bin/env Rscript
# Per-cell-type figure (manuscript Figure 3), human and mouse together.
#
#   A  per-cell-type F1 in each human query study, one column block per classifier
#   B  the same for mouse
#   C  F1 against query support (author-labelled cells of that type in the
#      sample) at the production setting of each organism, one point per
#      sample x cell type, colour = family, shape = organism, large points =
#      per-cell-type medians, lines = binned medians.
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
FAMILY_COLS  <- c(Glutamatergic = "#0072B2", GABAergic = "#D55E00", Astrocyte = "#009E73",
                  Oligodendrocyte = "#CC79A7", OPC = "#E69F00", Immune = "#56B4E9",
                  Vascular = "#999999", `Neural stem cell` = "#000000")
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

heatmap_panel <- function(org) {
  d <- hm[organism == org]
  ord <- ct_order[organism == org][order(m), label]
  d[, label := factor(label, levels = ord)]
  d[, method := factor(METHODS[method], levels = METHODS)]
  ggplot(d, aes(study, label, fill = f1)) +
    geom_tile() +
    facet_grid(. ~ method) +
    scale_fill_viridis_c(limits = c(0, 1), name = "F1", breaks = c(0, 0.5, 1)) +
    scale_x_discrete(expand = c(0, 0)) +
    scale_y_discrete(expand = c(0, 0)) +
    labs(x = NULL, y = NULL, title = org)
}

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
BREAKS <- c(-0.01, 0.31, 0.61, 0.91, 1.21, 1.51, 2.01)   # 1, 2-4, 5-8, 9-16, 17-32, 33-100 cells
bins <- prod[, .(f1 = median(f1_score), lsup = median(lsup), n = .N),
             by = .(organism, bin = cut(lsup, BREAKS))][n >= 5][order(organism, lsup)]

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

lab <- rho[production == TRUE & predictor == "support",
           sprintf("%s \u03c1 = %.2f (%.2f)", organism, rho_points, rho_medians)]
fam_levels <- intersect(names(FAMILY_COLS), unique(prod$family))

scatter <- ggplot(prod, aes(lsup, f1_score)) +
  geom_point(aes(colour = family, shape = organism), alpha = 0.25, size = 0.8,
             position = position_jitter(width = 0.03, height = 0, seed = 1)) +
  geom_line(data = bins, aes(lsup, f1, linetype = organism), linewidth = 0.8, colour = "black") +
  geom_point(data = med, aes(lsup, f1, fill = family, shape = organism), size = 2.6,
             colour = "black", stroke = 0.4) +
  scale_shape_manual(values = c(Human = 21, Mouse = 24), name = "Organism") +
  scale_colour_manual(values = FAMILY_COLS, breaks = fam_levels, guide = "none") +
  scale_fill_manual(values = FAMILY_COLS, breaks = fam_levels, name = "Family") +
  scale_linetype_manual(values = ORG_LINES, name = "Organism") +
  scale_x_continuous(breaks = log10(c(1, 3, 10, 30, 100)), labels = c(1, 3, 10, 30, 100)) +
  scale_y_continuous(limits = c(0, 1), breaks = c(0, 0.5, 1)) +
  labs(x = "Query support (cells)", y = "F1", subtitle = paste(lab, collapse = "\n")) +
  guides(shape = guide_legend(override.aes = list(fill = "grey60", size = 2.6), order = 1),
         linetype = guide_legend(order = 1),
         fill = guide_legend(override.aes = list(shape = 21, size = 2.6), order = 2, ncol = 1))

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

p_a <- heatmap_panel("Human") + labs(tag = "A") + base + hm_theme +
  theme(legend.position = "right")
p_b <- heatmap_panel("Mouse") + labs(tag = "B") + base + hm_theme + theme(legend.position = "none")
p_c <- scatter + labs(tag = "C") + base +
  theme(legend.position = "bottom", legend.box = "vertical", legend.box.just = "left",
        legend.key.size = unit(4, "mm"), legend.margin = margin(0, 0, 0, 0),
        legend.title.position = "top",
        legend.spacing.y = unit(0.5, "mm"),
        plot.subtitle = element_text(size = PT$text))

# Each panel is wrapped so its legend and labels do not set the widths of the others
fig <- wrap_elements(full = p_a) /
  ((wrap_elements(full = p_b) | wrap_elements(full = p_c)) + plot_layout(widths = c(1.65, 1))) +
  plot_layout(heights = c(1.08, 1))
png_path <- file.path(a$outdir, paste0(a$prefix, ".png"))
ggsave(png_path, fig, width = 7.2, height = 9.6, dpi = 400, bg = "white")

inputs <- c(label_file(a$hs_dir), label_file(a$mm_dir), hs_map, a$mm_map)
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
