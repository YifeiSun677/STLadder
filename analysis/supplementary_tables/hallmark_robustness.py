"""Robustness of the Hallmark programme analysis (Table S2, Fig. 3a,b) to correlation between genes.

Original test (results_4_models/baseline_figs/scripts/region_mean_msigdb_enrichment.R): two-sided Wilcoxon
rank-sum of Delta_g (mean model PCC - mean baseline PCC, over the eight models) for in-set vs out-of-set genes,
BH over the 42 Hallmark sets. It treats genes as independent.

Added here, per baseline (region mean; local ridge):
  (1) correlation-adjusted rank-sum test (limma::rankSumTestWithCorrelation, the rank version of CAMERA;
      Wu & Smyth 2012). The inter-gene correlation of a set is the mean pairwise Pearson correlation of the genes'
      per-patient Delta_gp across the eight held-out patients, (a) raw and (b) after centring each patient's
      Delta_gp on its mean over all genes (removes patient-wide shifts, which affect in-set and out-of-set genes
      alike); and (c) limma's default fixed correlation of 0.01.
  (2) patient-level competitive test: per patient, mean Delta_gp over the set minus mean over the rest;
      two-sided exact Wilcoxon signed-rank over the eight patients.
  (3) leave-one-gene-out: for each set with FDR < 0.05 in the original test, drop each gene in turn from the
      analysis and recompute the original test (other sets unchanged) -> largest FDR and smallest |r_rb|.
Outputs: results_4_models/baseline_figs/hallmark_robustness.csv
Run: python3 supplementary_src/hallmark_robustness.py
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm, rankdata, wilcoxon
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings('ignore')
SCI = '/Users/yifei/Documents/science'
BF = f'{SCI}/results_4_models/baseline_figs'
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ['ST-Net', 'HisToGene', 'Hist2ST', 'DeepPT', 'BLEEP', 'TRIPLEX', 'Path2Space', 'STFlow']
BASES = {'region_mean': ('pcc_ann.csv', 'Region mean'), 'ridge_local': ('pcc_all.csv', 'Ridge local')}

mp = pd.read_csv(f'{HERE}/hallmark_panel_map.csv')
SETS = {gs: sorted(set(g)) for gs, g in mp.groupby('gs_name').gene}


def rank_sum_corr(stat, in_set, rho):
    """limma::rankSumTestWithCorrelation (df = Inf), two-sided P and the original U-based effect."""
    n = len(stat); r = rankdata(stat); r1 = r[in_set]; n1 = len(r1); n2 = n - n1
    U = n1 * n2 + n1 * (n1 + 1) / 2 - r1.sum()
    mu = n1 * n2 / 2
    if rho == 0 or n1 == 1:
        s2 = n1 * n2 * (n + 1) / 12
    else:
        s2 = (np.arcsin(1) * n1 * n2 + np.arcsin(0.5) * n1 * n2 * (n2 - 1)
              + np.arcsin(rho / 2) * n1 * (n1 - 1) * n2 * (n2 - 1)
              + np.arcsin((rho + 1) / 2) * n1 * (n1 - 1) * n2) / (2 * np.pi)
    _, cnt = np.unique(r, return_counts=True)
    s2 *= 1 - (cnt ** 3 - cnt).sum() / (n * (n + 1) * (n - 1))
    p_less = norm.sf((U - 0.5 - mu) / np.sqrt(s2))       # set ranks low
    p_greater = norm.cdf((U + 0.5 - mu) / np.sqrt(s2))   # set ranks high
    return min(1.0, 2 * min(p_less, p_greater))


def mean_offdiag_corr(X):
    """X: genes x patients. Mean pairwise Pearson correlation between rows (genes)."""
    X = X[np.isfinite(X).all(1) & (X.std(1) > 0)]
    if len(X) < 2:
        return np.nan
    C = np.corrcoef(X)
    k = len(C)
    return (C.sum() - k) / (k * (k - 1))


rows = []
for slug, (fn, bname) in BASES.items():
    full = pd.read_csv(f'{BF}/{slug}_genes/_full.csv').set_index('gene')
    orig = pd.read_csv(f'{BF}/{slug}_genes/enrichment_msigdb_rank.csv').query('coll == "Hallmark"').set_index('gs_name')
    d = full.delta_pcc                                       # the Delta_g used in the paper
    # per-patient Delta_gp: mean over models of (model - baseline) on that model's scale
    pc = pd.read_csv(f'{BF}/scripts/{fn}')
    k = ['model', 'patient', 'gene']
    pr = pc[pc.comparator == 'Model'][k + ['pcc']].merge(
        pc[pc.comparator == bname][k + ['pcc']], on=k, suffixes=('_m', '_b')).dropna()
    pr['d'] = pr.pcc_m - pr.pcc_b
    D = pr.groupby(['gene', 'patient']).d.mean().unstack()          # genes x 8 patients
    Dc = D - D.mean(0)                                               # centred on each patient's mean
    # universe: the genes of the original R test (exported by R; reproduce its P first)
    UNIV = open(f'{HERE}/hallmark_universe.txt').read().split()   # panel genes mappable to MSigDB H + GO:BP (745)
    U = d.index[d.notna() & d.index.isin(UNIV)]
    chk = []
    for gs, genes in SETS.items():
        ins = U.isin(genes)
        chk.append((gs, mannwhitneyu(d[U][ins], d[U][~ins], alternative='two-sided', method='asymptotic').pvalue))
    chk = pd.Series(dict(chk))
    print(slug, 'reproduces original P: max |log10 ratio| =',
          float(np.nanmax(np.abs(np.log10(chk[orig.index] / orig.p)))))
    for gs, genes in SETS.items():
        ins = U.isin(genes)
        x = d[U].to_numpy()
        rho_raw = mean_offdiag_corr(D.loc[D.index.intersection(genes)].to_numpy())
        rho_c = mean_offdiag_corr(Dc.loc[Dc.index.intersection(genes)].to_numpy())
        # patient-level competitive statistic
        inP = D.index.isin(genes)
        comp = D[inP].mean(0) - D[~inP].mean(0)
        rows.append(dict(baseline=slug, gs_name=gs, n=int(ins.sum()), r_rb=orig.loc[gs, 'rank_biserial'],
                         p_orig=orig.loc[gs, 'p'], fdr_orig=orig.loc[gs, 'p_bh'],
                         rho_raw=rho_raw, rho_centred=rho_c,
                         p_cam_raw=rank_sum_corr(x, ins, max(rho_raw, 0)),
                         p_cam_centred=rank_sum_corr(x, ins, max(rho_c, 0)),
                         p_cam_001=rank_sum_corr(x, ins, 0.01),
                         patients_pos=int((comp > 0).sum()),
                         p_patient=wilcoxon(comp, method='exact').pvalue))
    # leave-one-gene-out for the sets significant in the original test
    sig = orig.index[orig.p_bh < 0.05]
    for gs in sig:
        fdrs, rbs = [], []
        for g in SETS[gs]:
            if g not in U:
                continue
            U2 = U.drop(g); ins = U2.isin(SETS[gs]); x = d[U2]
            p = mannwhitneyu(x[ins], x[~ins], alternative='two-sided', method='asymptotic')
            rb = 2 * p.statistic / (ins.sum() * (~ins).sum()) - 1
            ps = orig.p.copy(); ps[gs] = p.pvalue
            fdrs.append(multipletests(ps, method='fdr_bh')[1][list(ps.index).index(gs)]); rbs.append(rb)
        for r in rows:
            if r['baseline'] == slug and r['gs_name'] == gs:
                r.update(logo_max_fdr=max(fdrs), logo_min_abs_rrb=min(abs(v) for v in rbs), logo_n=len(fdrs))

R = pd.DataFrame(rows)
for col in ['p_cam_raw', 'p_cam_centred', 'p_cam_001', 'p_patient']:
    R['fdr' + col[1:]] = R.groupby('baseline')[col].transform(lambda p: multipletests(p, method='fdr_bh')[1])
R.to_csv(f'{BF}/hallmark_robustness.csv', index=False, float_format='%.5g')

pd.set_option('display.width', 250)
show = ['gs_name', 'n', 'r_rb', 'fdr_orig', 'rho_raw', 'rho_centred', 'fdr_cam_raw', 'fdr_cam_centred',
        'fdr_cam_001', 'patients_pos', 'p_patient', 'fdr_patient', 'logo_max_fdr', 'logo_min_abs_rrb']
for slug in BASES:
    x = R[R.baseline == slug]
    print(f'\n===== {slug}: sets with FDR < 0.05 in any test')
    keep = (x[['fdr_orig', 'fdr_cam_raw', 'fdr_cam_centred', 'fdr_cam_001', 'fdr_patient']] < 0.05).any(axis=1)
    print(x[keep].sort_values('fdr_orig')[show].assign(gs_name=lambda t: t.gs_name.str.replace('HALLMARK_', ''))
          .round(3).to_string(index=False))
    print('n significant (FDR<0.05):', {c: int((x[c] < 0.05).sum()) for c in
                                         ['fdr_orig', 'fdr_cam_raw', 'fdr_cam_centred', 'fdr_cam_001', 'fdr_patient']})
    print('median within-set correlation: raw', round(x.rho_raw.median(), 3), 'centred', round(x.rho_centred.median(), 3))
