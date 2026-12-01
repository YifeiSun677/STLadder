## Hallmark membership of the 833 panel genes (same symbol mapping and 5-300 size filter as
## results_4_models/baseline_figs/scripts/region_mean_msigdb_enrichment.R). Run from supplementary/.
suppressMessages({library(dplyr); library(readr); library(msigdbr)})
g <- read_csv("/Users/yifei/Documents/science/results_4_models/baseline_figs/region_mean_genes/gene_groups.csv", show_col_types = FALSE)
sets <- bind_rows(
  msigdbr(species = "Homo sapiens", collection = "H") |> mutate(coll = "Hallmark"),
  msigdbr(species = "Homo sapiens", collection = "C5", subcollection = "GO:BP") |> mutate(coll = "GO:BP"))
sym_map <- sets |> distinct(gene_symbol, db_gene_symbol)
panel <- g$gene
direct <- intersect(panel, sets$gene_symbol)
alias <- sym_map |> filter(db_gene_symbol %in% setdiff(panel, direct), db_gene_symbol != gene_symbol) |>
  distinct(db_gene_symbol, .keep_all = TRUE)
map <- bind_rows(tibble(panel = direct, msig = direct), tibble(panel = alias$db_gene_symbol, msig = alias$gene_symbol))
gs <- sets |> filter(coll == "Hallmark") |> inner_join(map, by = c("gene_symbol" = "msig"), relationship = "many-to-many") |>
  distinct(gs_name, gene = panel) |> group_by(gs_name) |> filter(n() >= 5, n() <= 300) |> ungroup()
write_csv(gs, "hallmark_panel_map.csv")
cat(n_distinct(gs$gs_name), "sets\n")
