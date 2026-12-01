## Region-mean baseline: Hallmark and GO:BP enrichment of the gene groups, background = the 833-gene panel.
##  (1) ORA: one-sided hypergeometric test of each query group vs gene sets restricted to the panel
##      (sets with 5-300 panel genes), BH within collection x query.
##  (2) Rank test using all 833 genes: Wilcoxon rank-sum of delta_pcc (mean model PCC - region-mean PCC)
##      in-set vs out-of-set, BH within collection. Positive effect = models beat the region mean more on this set.
## Panel symbols are mapped to msigdbr symbols directly, then through HGNC previous/alias symbols in msigdbr.
## Inputs: ../region_mean_genes/gene_groups.csv. Run from the scripts dir.
suppressMessages({library(dplyr); library(readr); library(msigdbr)})
args <- commandArgs(trailingOnly = TRUE)
SLUG <- if (length(args) >= 1) args[1] else "region_mean"      # baseline: region_mean | ridge_local | ridge_context
OUT  <- file.path("..", paste0(SLUG, "_genes"))
g <- read_csv(file.path(OUT, "gene_groups.csv"), show_col_types = FALSE)

sets <- bind_rows(
  msigdbr(species = "Homo sapiens", collection = "H") |> mutate(coll = "Hallmark"),
  msigdbr(species = "Homo sapiens", collection = "C5", subcollection = "GO:BP") |> mutate(coll = "GO:BP"))
## symbol mapping: direct match, else via the db_gene_symbol column (source symbol) where it differs
sym_map <- sets |> distinct(gene_symbol, db_gene_symbol)
panel <- g$gene
direct <- intersect(panel, sets$gene_symbol)
alias <- sym_map |> filter(db_gene_symbol %in% setdiff(panel, direct), db_gene_symbol != gene_symbol) |>
  distinct(db_gene_symbol, .keep_all = TRUE)
map <- bind_rows(tibble(panel = direct, msig = direct), tibble(panel = alias$db_gene_symbol, msig = alias$gene_symbol))
cat(sprintf("panel genes found in MSigDB H+GO:BP: %d direct + %d via source symbol = %d of %d\n",
            length(direct), nrow(alias), nrow(map), length(panel)))
cat("not found:", paste(setdiff(panel, map$panel), collapse = ", "), "\n")

gs <- sets |> inner_join(map, by = c("gene_symbol" = "msig"), relationship = "many-to-many") |>
  distinct(coll, gs_name, gene = panel) |> group_by(coll, gs_name) |> filter(n() >= 5, n() <= 300) |> ungroup()
U <- unique(map$panel)                                     # background: mappable panel genes
gU <- g |> filter(gene %in% U)
Q <- list(win_all = "win_all", `win_>=7` = c("win_all", "win_7of8"), `win_>=6` = c("win_all", "win_7of8", "win_6of8"),
          lose_all = "lose_all", `lose_>=7` = c("lose_all", "lose_7of8"), `lose_>=6` = c("lose_all", "lose_7of8", "lose_6of8"))

ora <- bind_rows(lapply(names(Q), function(q) {
  qg <- gU$gene[gU$group %in% Q[[q]]]
  gs |> group_by(coll, gs_name) |> summarise(
    n_set = n(), overlap = sum(gene %in% qg), genes = paste(intersect(gene, qg), collapse = ";"), .groups = "drop") |>
    mutate(query = q, n_query = length(qg), n_bg = length(U), expected = n_set * n_query / n_bg,
           fold = overlap / expected,
           p = phyper(overlap - 1, n_set, n_bg - n_set, n_query, lower.tail = FALSE))
})) |> group_by(coll, query) |> mutate(p_bh = p.adjust(p, "BH")) |> ungroup() |>
  select(query, coll, gs_name, n_query, n_set, overlap, expected, fold, p, p_bh, genes) |> arrange(query, coll, p)
write_csv(ora, file.path(OUT, "enrichment_msigdb_ora.csv"))

d <- setNames(gU$delta_pcc, gU$gene)
rk <- gs |> group_by(coll, gs_name) |> summarise(
  n_set = n(), median_delta_in = median(d[gene]), median_delta_out = median(d[setdiff(U, gene)]),
  ## rank-biserial: P(in > out) - P(in < out), in [-1, 1]
  auc = { w <- wilcox.test(d[gene], d[setdiff(U, gene)], exact = FALSE); w$statistic / (n() * (length(U) - n())) },
  p = wilcox.test(d[gene], d[setdiff(U, gene)], exact = FALSE)$p.value,
  top_genes = paste(names(sort(d[gene], decreasing = median(d[gene]) > median(d)))[1:min(8, n())], collapse = ";"),
  .groups = "drop") |>
  mutate(rank_biserial = 2 * auc - 1) |> select(-auc) |>
  group_by(coll) |> mutate(p_bh = p.adjust(p, "BH")) |> ungroup() |> arrange(coll, p)
write_csv(rk, file.path(OUT, "enrichment_msigdb_rank.csv"))

show <- function(x, n = 8) print(as.data.frame(x), row.names = FALSE, digits = 3)
cat("\n== ORA: sets with BH < 0.1 ==\n")
show(ora |> filter(p_bh < 0.1) |> select(query, coll, gs_name, n_set, overlap, expected, fold, p, p_bh))
cat("\n== ORA: best set per query x collection (whether or not significant) ==\n")
show(ora |> group_by(query, coll) |> slice_min(p, n = 3, with_ties = FALSE) |>
       select(query, coll, gs_name, n_set, overlap, expected, p, p_bh))
cat("\n== Rank test: Hallmark, BH < 0.1 ==\n")
show(rk |> filter(coll == "Hallmark", p_bh < 0.1) |> select(gs_name, n_set, median_delta_in, rank_biserial, p, p_bh, top_genes))
cat("\n== Rank test: GO:BP top 15 each direction ==\n")
show(rk |> filter(coll == "GO:BP", rank_biserial > 0) |> slice_min(p, n = 15) |> select(gs_name, n_set, rank_biserial, p_bh))
show(rk |> filter(coll == "GO:BP", rank_biserial < 0) |> slice_min(p, n = 15) |> select(gs_name, n_set, rank_biserial, p_bh))
cat("\nGO:BP sets tested:", sum(rk$coll == "GO:BP"), " Hallmark sets tested:", sum(rk$coll == "Hallmark"), "\n")
