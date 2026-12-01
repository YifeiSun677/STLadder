"""
stladder/score.py -- score a NEW model against the STLadder baselines from its predictions.

Implements Methods, "Scoring a new model with STLadder". The new model must have been trained with
the same leave-one-patient-out folds (patients A-H of HER2ST) on the 833-gene panel
(panels/panel_833.txt). Nothing is retrained except the baselines, which are fitted on the model's
own expression scale:

  train mean       per-gene mean over the 7 training patients (PCC := 0 by definition)
  region mean      mean of the spot's pathologist label over the training patients' annotated
                   sections; compared on the held-out patient's annotated section only
  ridge (local)    ridge on frozen UNI features of the spot          (ridge.run_lopo, context local)
  ridge (context)  ridge on the spot + its 8 neighbours                (ridge.run_lopo, context ring1)
  [ridge (encoder)] optional: ridge on the frozen features of the model's own encoder (--encoder)

Measures (same definitions as the paper, Methods Eqs. pcc .. patients_won and Statistical tests):
  per-gene PCC pooled over the held-out patient's sections, mean over folds where defined;
  Delta PCC (median, IQR), genes won, patients won, paired Wilcoxon signed-rank tests across genes
  (normal approximation) and across the 8 patients (exact); Hallmark programme tests (Wilcoxon
  rank-sum of Delta_g in-set vs out-of-set, rank-biserial effect, BH over the 42 tested sets) against
  the region mean and ridge (local).

Input: a directory of .npz files (searched recursively), one per held-out section or per fold, each with
    pred     [n_spots, n_genes] float   predictions on the model's training scale
    spot_id  [n_spots] str              "XxY" array coordinates (or "SEC:XxY")
    genes    [n_genes] str              gene symbols (any order; must cover the 833-gene panel)
    section  str or [n_spots] str       optional if spot_id is "SEC:XxY" or the file is named <SEC>.npz
Every spot of every held-out section must be predicted by the fold that held out its patient.
Measured expression is recomputed here from the HER2ST counts on --target, so all comparisons use one truth.

Targets (ridge/data.py TARGETS): cpm_panel_ln, cp10k_panel_ln, cp10k_panel_log10, cp10k_full_log10,
mediannorm_panel_ln, raw_ln, stnet_lognorm. Use the one your model was trained on (paper Table 1).

    cd benchmark
    python -m stladder.score --preds /path/to/my_model_preds --target cp10k_panel_ln --name MyModel
    python -m stladder.score ... --fit-missing          # fit absent ridge baselines first (needs feature caches)
    python -m stladder.score ... --encoder cigar        # also compare with ridge on your encoder's features

Outputs (--out, default $RIDGE_OUT/stladder_<name>_<target>):
    per_gene_patient.csv   comparator x patient x gene PCC (pooled within patient)
    summary.csv            one row per baseline: median/IQR Delta PCC, genes won, patients won, P values
    hallmark_<baseline>.csv  Hallmark programme tests
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from ridge import config, data, run_lopo
from ridge.solver import gene_pcc

PATIENTS = config.PATIENTS
ANNOTATED = {"A": "A1", "B": "B1", "C": "C1", "D": "D1", "E": "E1", "F": "F1", "G": "G2", "H": "H1"}
UNI_SOURCE = "uni_hest112"
CONTEXTS = {"Ridge (local)": "local", "Ridge (context)": "ring1"}
HALLMARK_MAP = os.path.join(config.ST_BENCH, "panels", "hallmark_panel_map.csv")
HALLMARK_UNIVERSE = os.path.join(config.ST_BENCH, "panels", "hallmark_universe.txt")


# ------------------------------------------------------------------ inputs
def _section_of(f, z, n):
    if "section" in z.files:
        s = np.atleast_1d(z["section"]).astype(str)
        return np.repeat(s, n) if len(s) == 1 else s
    sid = z["spot_id"].astype(str)
    if ":" in sid[0]:
        return np.array([s.split(":")[0] for s in sid])
    return np.repeat(os.path.basename(f)[:-4], n)


def load_predictions(pred_dir, index, genes):
    """-> [n_index, G] float array (NaN where not predicted), rows in index order, columns = panel."""
    files = sorted(glob.glob(os.path.join(pred_dir, "**", "*.npz"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no .npz files under {pred_dir}")
    pos = dict(zip(index.key, index.row))
    P = np.full((len(index), len(genes)), np.nan)
    for f in files:
        z = np.load(f, allow_pickle=True)
        pred = np.asarray(z["pred"], np.float64)
        g = [str(x) for x in z["genes"]]
        missing = set(genes) - set(g)
        if missing:
            raise ValueError(f"{f}: {len(missing)} panel genes missing, e.g. {sorted(missing)[:5]}")
        col = [g.index(x) for x in genes]
        secs = _section_of(f, z, len(pred))
        rows = [pos.get(data.make_key(s, i)) for s, i in zip(secs, z["spot_id"])]
        bad = sum(r is None for r in rows)
        if bad:
            raise ValueError(f"{f}: {bad} spots not in the HER2ST index (check spot_id = 'XxY' array coords)")
        P[rows] = pred[:, col]
    unpred = index.section[np.isnan(P).any(1)].unique()
    if len(unpred):
        raise ValueError(f"spots without predictions in sections {sorted(unpred)}")
    return P


def load_ridge_run(tag, index, genes, fit_missing, source, context, target):
    run_dir = os.path.join(config.OUTPUT_DIR, tag)
    if not glob.glob(os.path.join(run_dir, "fold_*", "preds", "*.npz")):
        if not fit_missing:
            raise FileNotFoundError(f"baseline run {run_dir} not found; rerun with --fit-missing "
                                    f"(needs the {source} feature cache, see ridge/RUNBOOK.md)")
        run_lopo.main(["--model", "ridge", "--source", source, "--context", context, "--target", target])
    return load_predictions(run_dir, index, genes)


# ------------------------------------------------------------------ metrics
def pooled_pcc(pred, truth, index, genes, rows=None):
    """Per patient, per gene PCC over the held-out patient's spots (sections pooled) -> long table."""
    out = []
    for p in PATIENTS:
        m = (index.patient.values == p) if rows is None else (index.patient.values == p) & rows
        out.append(pd.DataFrame(dict(patient=p, gene=genes, pcc=gene_pcc(pred[m], truth[m]))))
    return pd.concat(out, ignore_index=True)


def region_mean_pred(truth, labels, index):
    """Region-mean prediction for every labelled spot: label means over the 7 training patients."""
    pred = np.full(truth.shape, np.nan)
    lab = labels != None  # noqa: E711  (object array)
    for p in PATIENTS:
        tr = lab & (index.patient.values != p)
        te = lab & (index.patient.values == p)
        means = {l: truth[tr & (labels == l)].mean(0) for l in set(labels[tr])}
        fallback = truth[tr].mean(0)
        for r in np.where(te)[0]:
            pred[r] = means.get(labels[r], fallback)
    return pred


def compare(model, base, name):
    """model, base: long tables (patient, gene, pcc). Paired on gene-fold pairs defined for both."""
    pr = model.merge(base, on=["patient", "gene"], suffixes=("_m", "_b")).dropna()
    g = pr.groupby("gene")[["pcc_m", "pcc_b"]].mean()
    p = pr.groupby("patient")[["pcc_m", "pcc_b"]].mean()
    d = g.pcc_m - g.pcc_b
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p_gene = stats.wilcoxon(g.pcc_m, g.pcc_b, method="approx", correction=True).pvalue
        p_pat = stats.wilcoxon(p.pcc_m, p.pcc_b, method="exact").pvalue
    q1, med, q3 = np.percentile(d, [25, 50, 75])
    row = dict(baseline=name, n_genes=len(g), median_pcc_model=g.pcc_m.median(), median_pcc_baseline=g.pcc_b.median(),
               median_delta=med, delta_q1=q1, delta_q3=q3, genes_won=float((d > 0).mean()),
               patients_won=int((p.pcc_m > p.pcc_b).sum()), n_patients=len(p),
               p_gene=p_gene, p_patient=p_pat)
    return row, d


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def hallmark(delta):
    """Wilcoxon rank-sum of Delta_g in-set vs out-of-set over the mappable panel genes (as the paper)."""
    sets = pd.read_csv(HALLMARK_MAP)
    with open(HALLMARK_UNIVERSE) as f:
        U = [ln.strip() for ln in f if ln.strip()]
    d = delta.reindex(U).dropna()
    rows = []
    for name, grp in sets.groupby("gs_name"):
        inside = d.index.isin(grp.gene)
        x, y = d[inside], d[~inside]
        if not 5 <= len(x) <= 300:
            continue
        u, pv = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic", use_continuity=True)
        rows.append(dict(gene_set=name, n_set=len(x), median_delta_in=x.median(), median_delta_out=y.median(),
                         rank_biserial=2 * u / (len(x) * len(y)) - 1, p=pv))
    res = pd.DataFrame(rows)
    res["p_bh"] = bh(res.p)
    return res.sort_values("p")


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True, help="directory of the new model's .npz predictions")
    ap.add_argument("--target", required=True, help="expression scale the model was trained on")
    ap.add_argument("--name", default="new_model")
    ap.add_argument("--encoder", choices=sorted(config.FEATURE_SOURCES),
                    help="also compare with ridge on this frozen encoder's features (encoder-matched control)")
    ap.add_argument("--fit-missing", action="store_true", help="fit ridge baselines that are not on disk yet")
    ap.add_argument("--out")
    a = ap.parse_args(argv)

    index = data.build_index()
    genes = data.load_panel()
    counts, lib_full = data.load_counts(index, genes)
    truth = data.make_target(a.target, counts, lib_full, index.section.values, keys=index.key.values).astype(np.float64)
    pred = load_predictions(a.preds, index, genes)
    out = a.out or os.path.join(config.OUTPUT_DIR, f"stladder_{a.name}_{a.target}")
    os.makedirs(out, exist_ok=True)

    labels = data.load_region_labels(index)
    ann = np.array([ANNOTATED[s[0]] == s for s in index.section.values]) & (labels != None)  # noqa: E711
    tables = {"Model": pooled_pcc(pred, truth, index, genes),
              "Model (annotated)": pooled_pcc(pred, truth, index, genes, ann)}
    tables["Train mean"] = tables["Model"].assign(pcc=0.0)
    tables["Region mean"] = pooled_pcc(region_mean_pred(truth, labels, index), truth, index, genes, ann)
    ridges = {k: (UNI_SOURCE, c) for k, c in CONTEXTS.items()}
    if a.encoder:
        ridges[f"Ridge ({a.encoder}, local)"] = (a.encoder, "local")
    for k, (src, ctx) in ridges.items():
        tag = run_lopo.default_tag("ridge", src, ctx, a.target)
        tables[k] = pooled_pcc(load_ridge_run(tag, index, genes, a.fit_missing, src, ctx, a.target),
                               truth, index, genes)

    pd.concat([t.assign(comparator=k) for k, t in tables.items()]).to_csv(
        os.path.join(out, "per_gene_patient.csv"), index=False)
    rows, deltas = [], {}
    for k in tables:
        if k.startswith("Model"):
            continue
        ref = tables["Model (annotated)"] if k == "Region mean" else tables["Model"]
        row, deltas[k] = compare(ref, tables[k], k)
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.insert(0, "model", a.name)
    summary.insert(1, "target", a.target)
    summary.to_csv(os.path.join(out, "summary.csv"), index=False)
    for k, slug in (("Region mean", "region_mean"), ("Ridge (local)", "ridge_local")):
        hallmark(deltas[k]).to_csv(os.path.join(out, f"hallmark_{slug}.csv"), index=False)
    with open(os.path.join(out, "run.json"), "w") as f:
        json.dump(dict(preds=os.path.abspath(a.preds), target=a.target, name=a.name, encoder=a.encoder), f, indent=1)

    pd.set_option("display.width", 160)
    print(summary.drop(columns=["model", "target"]).round(4).to_string(index=False))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
