"""TCGA-BRCA: what the pseudo-bulk endpoint supports at patient level (referee report, item 12).

Inputs as figures/fig6/build_fig6_data.py: pseudo-bulk (frozen slides, mean of 8 folds), bulk RNA-seq panel CPM,
cohort strata. r_p = Pearson r across the 833 panel genes between log1p(pseudo-bulk) and log1p(bulk) (Eq. tcga_r);
r_base = the same for the HER2ST average profile.

(a) Gain over the average profile, r_p - r_base, by clinical group: median, patients with a gain, and a two-sided
    Wilcoxon signed-rank test over the group's patients.
(b) Patient identity: does a patient's own slide predict that patient's bulk profile better than the slides of other
    patients in the same group? For patient p, r_pp versus the mean of r_qp over the other patients q of p's group
    (the expectation of a within-group shuffle of slide-RNA pairs). Median difference, patients with a positive
    difference, Wilcoxon over patients; and a within-group permutation test of the median r (B = 2000).
(c) Prespecified genes (the subtype markers of the He et al. transfer analysis): Spearman correlation across
    patients between predicted and measured expression, over all 100 patients (95% bootstrap CI over patients)
    and within each clinical group.
Outputs: tcga_results/patient_level/*.csv, supplementary/tableS_tcga_patient.tex
Run: python3 supplementary_src/tcga_patient_level.py
"""
import glob
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

warnings.filterwarnings('ignore')
SCI = '/Users/yifei/Documents/science'
TC = f'{SCI}/tcga_results/tcga'
META = f'{SCI}/tcga_upload/meta'
OUT = f'{SCI}/tcga_results/patient_level'
TEX = f'{SCI}/supplementary'
os.makedirs(OUT, exist_ok=True)
MODELS = ['histogene', 'hist2st', 'stnet', 'deeppt', 'bleep', 'triplex', 'path2space', 'stflow', 'ridge_uni']
NAME = {'histogene': 'HisToGene', 'hist2st': 'Hist2ST', 'stnet': 'ST-Net', 'deeppt': 'DeepPT', 'bleep': 'BLEEP',
        'triplex': 'TRIPLEX', 'path2space': 'Path2Space', 'stflow': 'STFlow', 'ridge_uni': 'Ridge (UNI)'}
GROUPS = ['HER2pos', 'LumA', 'LumB', 'Basal']
GNAME = {'HER2pos': 'HER2-positive', 'LumA': 'Luminal A', 'LumB': 'Luminal B', 'Basal': 'Basal-like'}
MARKERS = {'HER2 amplicon': ['ERBB2', 'GRB7'], 'Luminal': ['ESR1', 'PGR', 'FOXA1', 'GATA3'],
           'Proliferation': ['MKI67', 'BIRC5', 'UBE2C'], 'Basal keratins': ['KRT5', 'KRT14', 'KRT17']}
rng = np.random.default_rng(20261130)

rna = pd.read_csv(f'{META}/rna/rna_panel_cpm.tsv', sep='\t', index_col=0)
coh = pd.read_csv(f'{META}/cohort.csv', index_col=0)
PB = {}
for m in MODELS:
    pb = pd.read_csv(f'{TC}/pseudobulk_{m}.tsv.gz', sep='\t', dtype={'fold': str})
    genes = [c for c in pb.columns if c not in ('model', 'fold', 'patient', 'cond', 'n_spots', 'n_windows')]
    PB[m] = pb[(pb.cond == 'frozen') & (pb.fold == 'mean')].set_index('patient')[genes]
GENES = list(PB['triplex'].columns)
PAT = sorted(set(PB['triplex'].index) & set(rna.index))
strat = coh.loc[PAT, 'stratum']
B = np.log1p(rna.loc[PAT, GENES].to_numpy(float))
fig6 = pd.read_csv(f'{SCI}/figures/fig6/fig6_tcga_patient.csv')
print('patients:', len(PAT), strat.value_counts().to_dict())


def rowcorr(X, Y):
    """Pearson r between every row of X and every row of Y -> (len X, len Y)."""
    Xc = X - X.mean(1, keepdims=True); Yc = Y - Y.mean(1, keepdims=True)
    Xc /= np.linalg.norm(Xc, axis=1, keepdims=True); Yc /= np.linalg.norm(Yc, axis=1, keepdims=True)
    return Xc @ Yc.T


rows_a, rows_b, rows_c = [], [], []
for m in MODELS:
    P = np.log1p(PB[m].loc[PAT, GENES].to_numpy(float))
    Rm = rowcorr(P, B)                                        # Rm[q, p] = r(prediction of q, bulk of p)
    r_true = np.diag(Rm)
    # check against Fig. 6 values
    f = fig6[fig6.model == m].set_index('patient').loc[PAT]
    assert np.allclose(f.r.to_numpy(), r_true, atol=1e-6), m
    d = f.delta.to_numpy()
    for g in ['All'] + GROUPS:
        sel = np.ones(len(PAT), bool) if g == 'All' else (strat == g).to_numpy()
        rows_a.append(dict(model=m, group=g, n=int(sel.sum()), median_gain=float(np.median(d[sel])),
                           patients_gain=int((d[sel] > 0).sum()), p=float(wilcoxon(d[sel]).pvalue)))
    # (b) identity within group
    did = np.empty(len(PAT))
    for i, p in enumerate(PAT):
        same = np.where((strat == strat.iloc[i]).to_numpy() & (np.arange(len(PAT)) != i))[0]
        did[i] = r_true[i] - Rm[same, i].mean()
    groups = strat.to_numpy()
    obs = np.median(r_true)
    null = []
    for _ in range(2000):
        perm = np.arange(len(PAT))
        for g in GROUPS:
            idx = np.where(groups == g)[0]; perm[idx] = rng.permutation(idx)
        null.append(np.median(Rm[perm, np.arange(len(PAT))]))
    for g in ['All'] + GROUPS:
        sel = np.ones(len(PAT), bool) if g == 'All' else groups == g
        rows_b.append(dict(model=m, group=g, n=int(sel.sum()), median_identity_gain=float(np.median(did[sel])),
                           patients_pos=int((did[sel] > 0).sum()), p=float(wilcoxon(did[sel]).pvalue),
                           p_perm=float((1 + np.sum(np.array(null) >= obs)) / 2001) if g == 'All' else np.nan))
    # (c) prespecified genes across patients
    for grp, gl in MARKERS.items():
        for gene in gl:
            j = GENES.index(gene); x, y = P[:, j], B[:, j]
            r = spearmanr(x, y).statistic
            bs = [spearmanr(x[i], y[i]).statistic for i in (rng.integers(0, len(PAT), len(PAT)) for _ in range(1000))]
            row = dict(model=m, marker_group=grp, gene=gene, r_all=r, lo=np.nanpercentile(bs, 2.5),
                       hi=np.nanpercentile(bs, 97.5))
            for g in GROUPS:
                s = groups == g
                row[f'r_{g}'] = spearmanr(x[s], y[s]).statistic
            rows_c.append(row)
A, Bt, Cg = pd.DataFrame(rows_a), pd.DataFrame(rows_b), pd.DataFrame(rows_c)
A.to_csv(f'{OUT}/gain_by_group.csv', index=False, float_format='%.5f')
Bt.to_csv(f'{OUT}/identity_test.csv', index=False, float_format='%.5g')
Cg.to_csv(f'{OUT}/marker_genes.csv', index=False, float_format='%.4f')

pd.set_option('display.width', 250)
print(A.pivot(index='model', columns='group', values='median_gain')[['All'] + GROUPS].round(3).to_string())
print(A.pivot(index='model', columns='group', values='patients_gain')[['All'] + GROUPS].to_string())
print(Bt.pivot(index='model', columns='group', values='median_identity_gain')[['All'] + GROUPS].round(4).to_string())
print(Bt.pivot(index='model', columns='group', values='patients_pos')[['All'] + GROUPS].to_string())
print(Bt[Bt.group == 'All'][['model', 'median_identity_gain', 'patients_pos', 'p', 'p_perm']].round(4).to_string(index=False))
print(Cg.pivot(index='gene', columns='model', values='r_all').round(2).to_string())
print(Cg.groupby('gene')[[f'r_{g}' for g in GROUPS]].median().round(2).to_string())


# ---------------- LaTeX
def f3(x):
    return '---' if pd.isna(x) else (f'$-{abs(x):.3f}$' if x < 0 else f'${x:.3f}$')


def fp(p):
    return '$<0.001$' if p < 0.001 else f'{p:.3f}'


la = []
for m in MODELS:
    a = A[A.model == m].set_index('group'); b = Bt[Bt.model == m].set_index('group')
    cells = [NAME[m]]
    for g in ['All'] + GROUPS:
        cells.append(f"{f3(a.loc[g, 'median_gain'])} ({a.loc[g, 'patients_gain']}/{a.loc[g, 'n']})")
    cells += [f"{f3(b.loc['All', 'median_identity_gain'])} ({b.loc['All', 'patients_pos']}/100)",
              fp(b.loc['All', 'p']), fp(b.loc['All', 'p_perm'])]
    la.append(' & '.join(cells) + r' \\')
lc = []
for grp, gl in MARKERS.items():
    for gene in gl:
        c = Cg[Cg.gene == gene].set_index('model')
        mods = c.loc[MODELS[:-1]]
        cells = [grp if gene == gl[0] else '', f'\\textit{{{gene}}}',
                 f"{mods.r_all.median():.2f} ({mods.r_all.min():.2f} to {mods.r_all.max():.2f})",
                 f"{c.loc['ridge_uni', 'r_all']:.2f} [{c.loc['ridge_uni', 'lo']:.2f}, {c.loc['ridge_uni', 'hi']:.2f}]"]
        cells += [f"{mods[f'r_{g}'].median():.2f}" for g in GROUPS]
        lc.append(' & '.join(cells) + r' \\')

tex = r"""\begin{table}[p]
\centering
\small
\caption{\textbf{TCGA-BRCA at the patient level.}
The endpoint of Fig.~6c,d measures how well a patient's 833-gene profile is reconstructed: $r_p$ is the Pearson
correlation across genes, within each patient, between the pseudo-bulk prediction from the patient's frozen slides and
bulk RNA-seq (Methods). The cohort was sampled by clinical group (40 HER2-positive patients, and 20 HER2-negative
patients of each of the luminal A, luminal B and basal-like PAM50 subtypes), so HER2-positive patients make up 40\% of
the cohort but 22\% of the eligible patients.
\textbf{(a)} Gain over the image-free average profile, $r_p - r^{\mathrm{base}}_p$: median over the group's patients
(patients with a gain / patients). Patient identity: the patient's $r_p$ minus the mean correlation between the slides
of the other patients of the same clinical group and this patient's bulk profile, which is the expected value under a
within-group shuffle of slide--RNA pairs; median over the 100 patients (patients with a positive difference), two-sided
Wilcoxon signed-rank test over patients ($P$), and a permutation test of the median $r_p$ against 2,000 within-group
shuffles ($P_{\mathrm{perm}}$).
\textbf{(b)} Prespecified genes, the subtype markers of the He et al.\ transfer analysis (Fig.~6b): Spearman
correlation across patients between predicted and measured expression. All patients, median over the eight deep
learning models (range) and ridge on UNI features [95\% bootstrap interval over patients]; within each clinical group,
median over the eight models. Correlations across all patients include the differences between groups that the
stratified sampling builds in.}
\label{tab:tcga_patient}
\vspace{0.5em}
\textbf{(a)}\\[0.3em]
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & \multicolumn{5}{c}{Gain over the average profile} & \multicolumn{3}{c}{Patient identity} \\
\cmidrule(lr){2-6}\cmidrule(l){7-9}
Model & All & HER2-positive & Luminal A & Luminal B & Basal-like & Gain & $P$ & $P_{\mathrm{perm}}$ \\
\midrule
""" + '\n'.join(la) + r"""
\bottomrule
\end{tabular}}

\vspace{1em}
\textbf{(b)}\\[0.3em]
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}llcccccc@{}}
\toprule
 & & \multicolumn{2}{c}{All patients ($n = 100$)} & \multicolumn{4}{c}{Within group, models} \\
\cmidrule(lr){3-4}\cmidrule(l){5-8}
Markers & Gene & Models & Ridge (UNI) & HER2-positive & Luminal A & Luminal B & Basal-like \\
\midrule
""" + '\n'.join(lc) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
open(f'{TEX}/tableS_tcga_patient.tex', 'w').write(tex)
print('wrote', f'{TEX}/tableS_tcga_patient.tex')
