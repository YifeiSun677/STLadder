# STLadder

Code for *What do histology-to-spatial-transcriptomics models learn? A baseline ladder shows where image-based gains arise*.

> **Draft.** Still to add: installation, environment files, licence and a Zenodo DOI.

## Layout

```
STLadder/
├── benchmark/        runs on the GPU machine (set ST_BENCH to this folder; run commands from here)
│   ├── stladder/     score a new model against the ladder           python -m stladder.score
│   ├── ridge/        the baselines: train mean, region mean, ridge (local / context),
│   │                 encoder-matched ridge, expression scales, folds, PCC; tests in ridge/tests
│   ├── panels/       833-gene panel, ST-Net gene order and denominator, Hallmark map of the panel
│   ├── results/gene_sets/   HVG / SVG / HER2-marker gene sets (built by analysis/gene_sets)
│   ├── stnet_port/ histogene/ hist2st/ deeppt/ bleep/ triplex/ path2space/ stflow/
│   │                 one folder per benchmarked model: data conversion, feature extraction,
│   │                 training (leave-one-patient-out), prediction and scoring
│   ├── external/     transfer to He et al. 2020 and TCGA-BRCA: download, conversion, one driver
│   │                 per model (run_<model>_he.py, run_<model>_tcga.py), scoring
│   ├── tcga/         TCGA-BRCA cohort selection, slide and RNA-seq preparation, pseudo-bulk
│   └── tsize/        training-size experiment (number of training patients)
├── analysis/         runs on a laptop from the saved predictions
│   ├── gene_sets/            build_gene_sets.Rmd: HVG / SVG / marker sets
│   ├── common_truth/         shared loaders (ERBB2 maps, STFlow CP10k scoring, Moran's I per patient)
│   ├── baseline_comparisons/ per-gene PCC tables, paired tests, Hallmark tests, encoder-matched ridge
│   ├── supplementary_tables/ builders of the Supplementary Tables
│   └── training_size/        training-size summary plot
└── figures/          figure builders; shared style in figstyle.py, paper_theme.py, mpl2pptx.py
```

## What each part covers

| What | Where |
|---|---|
| The four baselines | `benchmark/ridge/run_lopo.py` (`--model train_mean / region_mean / ridge --context local / ring1`) |
| Encoder-matched ridge | `benchmark/ridge/run_lopo.py --source cigar / resnet50 / ctranspath / uni_hest112 --target <model scale>`; feature sources in `ridge/config.py` |
| Evaluation (folds, scales, PCC, tests) | `ridge/data.py` (scales), `ridge/solver.py` (PCC), `analysis/baseline_comparisons/` (pooled PCC, Wilcoxon tests, BH) |
| Data download and preprocessing | each model folder's `her2st*.py` / `build_cache.py`; `stnet_port/her2st_to_stnet.py`; `external/download_he.py`, `external/export_he_like.py`; `tcga/` |
| Feature extraction | `stflow/build_features.py` (UNI), `triplex/build_features.py` (CIGAR), `path2space/build_features.py` (CTransPath), `deeppt/01_extract_features.py` (ResNet-50); aligned for ridge by `ridge/features.py` |
| Model training code | one folder per model under `benchmark/`; changes to the original code (Supp. Table S9) are in each folder, e.g. `triplex/checkpointing.diff`, `stnet_port/patch_stnet.py` |
| Figure and table scripts | `figures/`, `analysis/supplementary_tables/` (see below) |
| Score a new model | `benchmark/stladder/score.py` (docstring gives the input format) |
| Gene lists and folds | `benchmark/panels/panel_833.txt`, `benchmark/results/gene_sets/`; folds = one held-out patient (A–H) each, defined in `ridge/config.py` |

Run instructions for the GPU steps are in `benchmark/ridge/RUNBOOK.md`, `benchmark/external/RUNBOOK_HE_STNET.md` and `benchmark/tcga/RUNBOOK_TCGA.md`.

## Scoring a new model

```bash
cd benchmark
python -m stladder.score --preds /path/to/preds --target cp10k_panel_ln --name MyModel [--encoder uni_hest112] [--fit-missing]
```

The script recomputes measured expression on `--target`, fits any missing ridge baselines (`--fit-missing`) and writes `summary.csv`, `per_gene_patient.csv` and `hallmark_*.csv`. Run on TRIPLEX's predictions, it reproduces the paper's TRIPLEX numbers for all four baselines (genes won, median ΔPCC, patients won and P values). Its Hallmark test reproduces all 42 sets for the region mean and ridge (local).

## Paper figures and tables

| Paper | Data | Plot |
|---|---|---|
| Fig. 1 | schematic, no code | |
| Fig. 2 | `analysis/baseline_comparisons/build_plot_data.py`, `plot_by_baseline_pub.R` | `figures/fig2/fig2.py` |
| Fig. 3 | `figures/fig4/build_fig4_data.py`, `analysis/baseline_comparisons/region_mean_gene_groups.py`, `region_mean_msigdb_enrichment.R` (run for `region_mean` and `ridge_local`) | `figures/fig3_genes/fig3.py` |
| Fig. 4 | `figures/fig4_spatial/build_maps.py`, `figures/fig5/build_fig5_data.py` | `figures/fig4_spatial/fig4.py` |
| Fig. 5 | `analysis/baseline_comparisons/encoder_sensitivity_data.py`, `benchmark/tsize/aggregate.py` | `figures/fig5_encoder/fig5.py` (runs `figures/fig3/fig3.py`) |
| Fig. 6 | `figures/fig6/build_fig6_data.py` | `figures/fig6/fig6.py` |
| Supp. Fig. S1 | as Fig. 4 | `figures/supp_genesets/figS_genesets.py` |
| Supp. Tables S1, S3 | `analysis/supplementary_tables/build_tables.py`, `hallmark_robustness.py` | |
| Supp. Table S2 | `analysis/supplementary_tables/common_scale.py` | |
| Supp. Table S4 | `analysis/supplementary_tables/build_tableS_regions.py` | |
| Supp. Table S5 | `analysis/supplementary_tables/noise_ceiling.py` | |
| Supp. Table S6 | `analysis/supplementary_tables/build_tableS_stflow_original.py` | |
| Supp. Table S7 | `analysis/supplementary_tables/tcga_patient_level.py` | |
| Supp. Table S8 | `benchmark/tcga/select_cohort.py` | |
| Supp. Table S10 | `analysis/supplementary_tables/build_tableS_within_section.py` | |

Folder names under `figures/` follow an earlier figure numbering. They are kept because scripts read each other's folders by name.

## Paths

`benchmark/` reads every path from environment variables, with RunPod defaults under `/workspace` (`WORKSPACE`, `ST_BENCH`, `HER2ST_ROOT`, `RIDGE_OUT`, ... in `ridge/config.py` and `external/common.py`). `analysis/` and `figures/` still use absolute local paths.
