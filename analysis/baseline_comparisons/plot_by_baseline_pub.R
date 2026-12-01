## Publication versions of the baseline comparisons: 4 baselines x 3 figures.
##   <baseline>_1_distribution   per-gene PCC, model vs baseline (paired Wilcoxon over genes)
##   <baseline>_2_genes_won      share of genes where the model's PCC is higher (one bar per model)
##   <baseline>_3_patients_won   held-out patients the model beats (paired Wilcoxon over 8 patients);
##                               train mean only: |mean PCC| < 0.005 drawn grey as a tie (test unchanged)
## Metric: per-gene PCC over all spots of the held-out patient (sections pooled); gene value =
## mean over the 8 LOPO folds; patient value = mean over genes. Each model and its baselines are
## scored on that model's training scale. Train mean is constant per gene, so its PCC is set to 0.
## Inputs: pcc_all.csv, pcc_ann.csv (build_plot_data.py). Run: Rscript plot_by_baseline_pub.R <scripts dir> <out dir>
suppressMessages({library(dplyr); library(tidyr); library(readr); library(ggplot2)})

args <- commandArgs(trailingOnly = TRUE)
D   <- if (length(args) >= 1) args[1] else "."
OUT <- if (length(args) >= 2) args[2] else file.path(D, "..")
dir.create(OUT, showWarnings = FALSE)

models <- c("ST-Net", "HisToGene", "Hist2ST", "DeepPT", "BLEEP", "TRIPLEX", "Path2Space", "STFlow")
scale_lab <- c(`ST-Net` = "log ratio", HisToGene = "log CP10k", Hist2ST = "log CP10k",
               DeepPT = "log CP10k, all", BLEEP = "ln CPM", TRIPLEX = "ln CPM",
               Path2Space = "median-norm", STFlow = "ln CP10k")
## two-line tick labels: model name over its scoring scale
xlab_expr <- setNames(sprintf("%s\n(%s)", models, scale_lab[models]), models)

BLUE <- "#2a78d6"; RED <- "#e34948"; BASE <- "#bdbdbd"; FONT <- "Helvetica"
TIE_GREY <- "#c9c9c9"
TIE <- c(train_mean = 0.005)   # patients-won panel: |mean PCC difference| below this is drawn as a tie
theme_pub <- theme_classic(base_size = 8, base_family = FONT) +
  theme(axis.text = element_text(colour = "black", size = 7),
        axis.text.x = element_text(size = 6.5, lineheight = 0.9, margin = margin(t = 3)),
        axis.title = element_text(colour = "black", size = 8),
        axis.line = element_line(linewidth = 0.3), axis.ticks = element_line(linewidth = 0.3),
        legend.position = "top", legend.justification = "left", legend.title = element_blank(),
        legend.text = element_text(size = 7), legend.key.size = unit(3, "mm"),
        legend.margin = margin(0, 0, 0, 0), legend.box.spacing = unit(1, "mm"),
        plot.margin = margin(4, 6, 4, 4))
theme_set(theme_pub)
stars <- function(p) as.character(cut(p, c(-Inf, .001, .01, .05, Inf), c("***", "**", "*", "ns")))
save2 <- function(p, name, w, h) {
  ggsave(file.path(OUT, paste0(name, ".pdf")), p, width = w, height = h, device = "pdf", useDingbats = FALSE)
  ggsave(file.path(OUT, paste0(name, ".png")), p, width = w, height = h, dpi = 300,
         device = ragg::agg_png, bg = "white")
}

## ------------------------------------------------------------------ data
all <- read_csv(file.path(D, "pcc_all.csv"), show_col_types = FALSE)
ann <- read_csv(file.path(D, "pcc_ann.csv"), show_col_types = FALSE)
long <- bind_rows(
  all |> select(model, comparator, patient, gene, pcc),
  all |> filter(comparator == "Model") |> mutate(comparator = "Train mean", pcc = 0) |>
    select(model, comparator, patient, gene, pcc),
  ann |> select(model, comparator, patient, gene, pcc) |>
    mutate(comparator = ifelse(comparator == "Model", "Model (annotated)", comparator)))

BASELINES <- list(
  train_mean    = list(name = "Train mean",      short = "train mean",      model = "Model"),
  region_mean   = list(name = "Region mean",     short = "region mean",     model = "Model (annotated)"),
  ridge_local   = list(name = "Ridge (local)",   short = "ridge (local)",   model = "Model", key = "Ridge local"),
  ridge_context = list(name = "Ridge (context)", short = "ridge (context)", model = "Model", key = "Ridge + context"))

stats_all <- list()
for (slug in names(BASELINES)) {
  B <- BASELINES[[slug]]; key <- if (is.null(B$key)) B$name else B$key
  ## paired values on a common gene mask (gene defined for both sides in that fold)
  pr <- long |> filter(comparator == key) |> select(model, patient, gene, base = pcc) |>
    inner_join(long |> filter(comparator == B$model) |> select(model, patient, gene, mod = pcc),
               by = c("model", "patient", "gene")) |>
    filter(!is.na(base), !is.na(mod))
  g <- pr |> group_by(model, gene) |> summarise(base = mean(base), mod = mean(mod), .groups = "drop") |>
    mutate(model = factor(model, models))
  p <- pr |> group_by(model, patient) |> summarise(base = mean(base), mod = mean(mod), .groups = "drop") |>
    mutate(model = factor(model, models), d = mod - base)

  ## tests: paired Wilcoxon signed-rank, two-sided, BH across the 8 models
  st <- g |> group_by(model) |>
    summarise(n_genes = n(), genes_won = mean(mod > base), median_delta = median(mod - base),
              p_gene = wilcox.test(mod, base, paired = TRUE, exact = FALSE)$p.value, .groups = "drop") |>
    left_join(p |> group_by(model) |>
                summarise(patients_won = sum(d > 0), n_patients = n(),
                          p_patient = wilcox.test(mod, base, paired = TRUE, exact = TRUE)$p.value, .groups = "drop"),
              by = "model") |>
    mutate(p_gene_BH = p.adjust(p_gene, "BH"), p_patient_BH = p.adjust(p_patient, "BH"),
           baseline = B$name)
  stats_all[[slug]] <- st
  write_csv(st |> select(model, genes_won, n_genes, patients_won, n_patients),
            file.path(OUT, paste0(slug, "_wins.csv")))

  ## ---------------------------------------------------------- 1. distribution
  dist <- g |> pivot_longer(c(base, mod), names_to = "who", values_to = "pcc") |>
    mutate(who = factor(ifelse(who == "mod", "Model", B$name), c(B$name, "Model")))
  if (slug == "train_mean") dist <- dist |> filter(who == "Model")
  top <- max(dist$pcc) + 0.04
  pos <- position_dodge(width = 0.82)
  p1 <- ggplot(dist, aes(model, pcc, fill = who)) +
    geom_hline(yintercept = 0, linetype = "dashed", colour = "grey45", linewidth = 0.3) +
    geom_violin(position = pos, colour = NA, scale = "width", width = 0.78, trim = TRUE) +
    geom_boxplot(aes(group = interaction(model, who)), position = pos, width = 0.13,
                 outlier.shape = NA, linewidth = 0.25, colour = "black", fill = "white") +
    ## star colour = direction of the median paired difference (blue: model higher, red: baseline higher)
    geom_text(data = st, aes(model, top, label = stars(p_gene_BH),
                             colour = ifelse(p_gene_BH >= .05, "black", ifelse(median_delta > 0, BLUE, RED))),
              inherit.aes = FALSE, size = 2.6, family = FONT, vjust = 0) +
    scale_colour_identity() +
    scale_fill_manual(values = setNames(c(BASE, BLUE), c(B$name, "Model")),
                      labels = c(B$name, "Deep model")) +
    scale_x_discrete(labels = xlab_expr) +
    scale_y_continuous(expand = expansion(mult = c(0.03, 0.08))) +
    labs(x = NULL, y = "Per-gene PCC")
  if (slug == "train_mean")
    p1 <- p1 + guides(fill = "none") +
      annotate("text", x = 8.45, y = 0, label = "Train mean", hjust = 0, vjust = -0.5,
               size = 2.3, family = FONT, colour = "grey30") +
      coord_cartesian(xlim = c(0.6, 8.6), clip = "off")
  save2(p1, paste0(slug, "_1_distribution"), 7.2, 3.0)

  ## ---------------------------------------------------------- 2. genes won
  ## one bar per model: share of genes where the model's PCC beats the baseline's
  p2 <- ggplot(st, aes(model, genes_won)) +
    geom_col(width = 0.62, fill = BLUE) +
    geom_hline(yintercept = 0.5, linetype = "dashed", colour = "grey35", linewidth = 0.3) +
    ## white-backed labels so the 50% line does not run through a value sitting on it
    geom_label(aes(label = sprintf("%.0f%%", 100 * genes_won)), vjust = -0.25, size = 2.4, family = FONT,
               fill = "white", linewidth = 0, label.padding = unit(0.6, "pt"), label.r = unit(0, "pt")) +
    scale_x_discrete(labels = xlab_expr) +
    scale_y_continuous(labels = function(x) paste0(100 * x, "%"), breaks = seq(0, 1, 0.25),
                       limits = c(0, 1.06), expand = expansion(mult = c(0, 0))) +
    labs(x = NULL, y = paste("Genes beating", B$short))
  save2(p2, paste0(slug, "_2_genes_won"), 7.2, 2.7)

  ## ---------------------------------------------------------- 3. patients won
  ## filled tile = the model's mean PCC over genes beats the baseline's for that held-out patient
  ## tie band: a patient whose mean PCC difference is within +/-TIE of 0 is drawn grey ("tie"), not won/lost.
  ## Used for the train mean only, where d is the model's own mean PCC and values near 0 flip sign by chance.
  tie <- if (slug %in% names(TIE)) TIE[[slug]] else 0
  pl <- p |> mutate(patient = factor(patient, rev(LETTERS[1:8])),
                    beat = factor(ifelse(abs(d) < tie, "tie", ifelse(d > 0, "win", "loss")), c("win", "tie", "loss")))
  hdr <- st |> left_join(pl |> group_by(model) |> summarise(n_win = sum(beat == "win"), n_tie = sum(beat == "tie")),
                         by = "model") |>
    mutate(lab = paste0(n_win, "/8", ifelse(n_tie > 0, sprintf(" (+%d tie)", n_tie), ""), " ",
                        ifelse(stars(p_patient_BH) == "ns", "", stars(p_patient_BH))),
           col = ifelse(p_patient_BH >= .05, "black", ifelse(patients_won > 4, BLUE, RED)))
  p3 <- ggplot(pl, aes(model, patient)) +
    geom_tile(aes(fill = beat), colour = "white", linewidth = 0.8) +
    geom_text(data = hdr, aes(model, 8.85, label = trimws(lab), colour = col), inherit.aes = FALSE,
              size = 2.5, family = FONT, fontface = "bold") +
    scale_colour_identity() +
    scale_fill_manual(values = c(win = BLUE, tie = TIE_GREY, loss = RED),
                      breaks = c("win", if (tie > 0) "tie", "loss"),
                      labels = c(paste("Deep model beats", B$short),
                                 if (tie > 0) sprintf("Tie (within \u00b1%.3f of the baseline)", tie),
                                 paste(sub("^(.)", "\\U\\1", B$short, perl = TRUE), "beats deep model"))) +
    scale_x_discrete(labels = xlab_expr, expand = expansion(add = 0.02)) +
    scale_y_discrete(expand = expansion(add = c(0.02, 1.0))) +
    coord_cartesian(clip = "off") +
    labs(x = NULL, y = "Held-out patient") +
    theme(axis.line = element_blank(), axis.ticks = element_blank(), plot.margin = margin(4, 6, 4, 4))
  save2(p3, paste0(slug, "_3_patients_won"), 7.2, 3.1)
}
write_csv(bind_rows(stats_all) |> relocate(baseline), file.path(OUT, "baseline_tests.csv"))
cat("written to", OUT, "\n")
