"""Supplementary table: data behind three statements of the programme section (main text L266, L310, L333).

(a) Per patient, the tumour - non-tumour difference of each programme group on the patient's annotated section,
    and how many patients share the direction (L266-267 "a median of five of eight patients"; L310 "seven of eight").
    Measured expression on scale 1 (ln CPM over the panel; the ridge run's truth). Tumour = invasive cancer +
    cancer in situ; non-tumour = immune infiltrate, breast glands, connective tissue, adipose tissue;
    undetermined dropped. Per gene: dz = (mean tumour - mean non-tumour) / s.d. over the section's labelled spots.
    Same definitions as figures/fig3_genes/region_consistency.py.
(b) Within invasive-cancer spots only, per-gene PCC of ridge (UNI, local) and of each deep model (L333-335),
    each model and its ridge on the model's own scale; ridge on scale 1 as quoted in the text.

Run:  python3 supplementary_src/build_tableS_regions.py
Outputs: supplementary/tableS_regions_{a,b}.csv, supplementary/tableS_regions.tex
"""
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import binomtest

warnings.filterwarnings('ignore')
SCI = '/Users/yifei/Documents/science'
sys.path.insert(0, f'{SCI}/st_benching')
sys.path.insert(0, f'{SCI}/st_benching/stflow')
from ridge import data  # noqa: E402
from ridge.solver import gene_pcc  # noqa: E402

R = f'{SCI}/results_4_models'
OUT = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'supplementary')  # LaTeX tables for Overleaf
PAT = list('ABCDEFGH')
ANN = {'A': 'A1', 'B': 'B1', 'C': 'C1', 'D': 'D1', 'E': 'E1', 'F': 'F1', 'G': 'G2', 'H': 'H1'}
MODELS = ['HisToGene', 'Hist2ST', 'ST-Net', 'DeepPT', 'BLEEP', 'TRIPLEX', 'Path2Space', 'STFlow']
SCALE = {'TRIPLEX': 'cpm_panel_ln', 'BLEEP': 'cpm_panel_ln', 'STFlow': 'cp10k_panel_log10',
         'HisToGene': 'cp10k_panel_log10', 'DeepPT': 'cp10k_full_log10', 'Path2Space': 'mediannorm_panel_ln',
         'Hist2ST': 'cp10k_panel_log10', 'ST-Net': 'stnet_lognorm'}
GROUPS = {
    'Immune/stromal': ['ALLOGRAFT_REJECTION', 'INTERFERON_GAMMA_RESPONSE', 'INTERFERON_ALPHA_RESPONSE',
                       'INFLAMMATORY_RESPONSE', 'IL6_JAK_STAT3_SIGNALING', 'COMPLEMENT',
                       'EPITHELIAL_MESENCHYMAL_TRANSITION', 'ANGIOGENESIS', 'COAGULATION'],
    'Growth/metabolism': ['MYC_TARGETS_V1', 'MTORC1_SIGNALING', 'CHOLESTEROL_HOMEOSTASIS'],
    'Proliferation': ['E2F_TARGETS', 'G2M_CHECKPOINT'],
}
TUMOUR = ['invasive cancer', 'cancer in situ']
MIN_SPOTS = 30

mp = pd.read_csv(f'{OUT}/hallmark_panel_map.csv')
GENESETS = {k: set(mp[mp.gs_name.isin('HALLMARK_' + s for s in v)].gene) for k, v in GROUPS.items()}


from ann_loaders import (ANN_SRC, LBL, load_npz, ridge_ann)  # noqa: E402


def tumour_pcc(A):
    """{P: (pred, truth, sid, genes)} -> per-gene PCC within invasive cancer, mean over patients."""
    rows = []
    for P in PAT:
        pred, truth, sid, genes = A[P]
        lab = np.array([LBL[P].get(s) for s in sid], dtype=object)
        m = lab == 'invasive cancer'
        if m.sum() < MIN_SPOTS:
            continue
        rows.append(pd.DataFrame(dict(patient=P, gene=genes, pcc=gene_pcc(pred[m], truth[m]))))
    return pd.concat(rows).groupby('gene').pcc.mean()


def group_median(s):
    out = {k: s[s.index.isin(v)].median() for k, v in GENESETS.items()}
    out['Whole panel'] = s.median()
    return out


# ---------------- (a) direction of the tumour - non-tumour difference
R1 = ridge_ann('ridge_uni_hest112_local_cpm_panel_ln')
dz_rows, n_rows = [], []
for P in PAT:
    _, T, sid, genes = R1[P]
    lab = np.array([LBL[P].get(s) for s in sid], dtype=object)
    keep = np.array([l not in (None, 'undetermined') for l in lab])
    T, lab = T[keep], lab[keep]
    tum = np.isin(lab, TUMOUR)
    sd = T.std(0); sd[sd == 0] = np.nan
    dz_rows.append(pd.Series((T[tum].mean(0) - T[~tum].mean(0)) / sd, index=genes, name=P))
    n_rows.append(dict(patient=P, section=ANN[P], n_tumour=int(tum.sum()), n_nontumour=int((~tum).sum()),
                       n_invasive=int((lab == 'invasive cancer').sum())))
dz = pd.DataFrame(dz_rows)                                   # patients x genes
sign_all = np.sign(dz.mean())                                # direction across patients, per gene
same = (np.sign(dz) == sign_all).sum()                       # per gene, patients sharing it (of 8)
a_rows = []
for k, gs in list(GENESETS.items()) + [('Whole panel', set(dz.columns))]:
    cols = [g for g in dz.columns if g in gs]
    prog = dz[cols].median(1)                                # per patient: median dz over the group's genes
    n_up = int((prog > 0).sum())
    a_rows.append(dict(group=k, n_genes=len(cols),
                       **{f'dz_{P}': prog[P] for P in PAT},
                       patients_tumour_higher=n_up,
                       p_sign_group=binomtest(max(n_up, 8 - n_up), 8, 0.5).pvalue,
                       share_genes_tumour_higher=float((dz[cols].mean() > 0).mean()),
                       median_patients_same_sign=float(same[cols].median())))
A = pd.DataFrame(a_rows)
A.to_csv(f'{OUT}/tableS_regions_a.csv', index=False)
print(A.round(3).to_string())
N = pd.DataFrame(n_rows)
print(N.to_string(index=False))

# ---------------- (b) within invasive cancer: models vs ridge on the same scale
b_rows = [dict(predictor='Ridge (UNI, local), scale 1', scale=1, **group_median(tumour_pcc(R1)))]
SCALE_NO = {'cpm_panel_ln': 1, 'cp10k_panel_log10': 2, 'cp10k_full_log10': 3, 'mediannorm_panel_ln': 4,
            'stnet_lognorm': 5}
ridge_cache, model_pcc, ridge_pcc = {}, {}, {}
for m in MODELS:
    tag = f'ridge_uni_hest112_local_{SCALE[m]}'
    if tag not in ridge_cache:
        ridge_cache[tag] = tumour_pcc(ridge_ann(tag))
    model_pcc[m] = tumour_pcc(ANN_SRC[m]())
    ridge_pcc[m] = ridge_cache[tag]
    gm, gr = group_median(model_pcc[m]), group_median(ridge_pcc[m])
    b_rows.append(dict(predictor=m, scale=SCALE_NO[SCALE[m]], **{k: gm[k] for k in gm},
                       **{f'ridge_{k}': gr[k] for k in gr}))
# mean over the 8 models of per-gene PCC, and of their ridge twins (as Eq. delta_programme)
mm = pd.concat(model_pcc, axis=1).mean(1); rr = pd.concat(ridge_pcc, axis=1).mean(1)
gm, gr = group_median(mm), group_median(rr)
b_rows.append(dict(predictor='Mean of 8 models', scale=np.nan, **gm, **{f'ridge_{k}': gr[k] for k in gr}))
B = pd.DataFrame(b_rows)
B.to_csv(f'{OUT}/tableS_regions_b.csv', index=False)
print(B.round(3).to_string())

# ---------------- LaTeX
GCOLS = ['Immune/stromal', 'Growth/metabolism', 'Proliferation', 'Whole panel']


def fz(x):
    return f'${x:.2f}$' if x >= 0 else f'$-{abs(x):.2f}$'


def fp(p):
    return f'{p:.3f}' if p >= 0.001 else '$<0.001$'


a_lines = []
for P in PAT:
    n = N.set_index('patient').loc[P]
    a_lines.append(' & '.join([P, ANN[P], str(n.n_tumour), str(n.n_nontumour)] +
                              [fz(A.set_index('group').loc[g, f'dz_{P}']) for g in GCOLS]) + r' \\')
Ai = A.set_index('group')
a_lines.append(r'\midrule')
a_lines.append(' & '.join(['\\multicolumn{4}{@{}l}{Patients with higher expression in tumour (of 8)}'] +
                          [str(int(Ai.loc[g, 'patients_tumour_higher'])) for g in GCOLS]) + r' \\')
a_lines.append(' & '.join(['\\multicolumn{4}{@{}l}{Two-sided sign test over patients, $P$}'] +
                          [fp(Ai.loc[g, 'p_sign_group']) for g in GCOLS]) + r' \\')
a_lines.append(' & '.join(['\\multicolumn{4}{@{}l}{Genes higher in tumour on average (\\%)}'] +
                          [f"{100 * Ai.loc[g, 'share_genes_tumour_higher']:.0f}" for g in GCOLS]) + r' \\')
a_lines.append(' & '.join(['\\multicolumn{4}{@{}l}{Per gene, patients sharing its direction (median, of 8)}'] +
                          [f"{Ai.loc[g, 'median_patients_same_sign']:.0f}" for g in GCOLS]) + r' \\')
a_lines.append(' & '.join(['\\multicolumn{4}{@{}l}{Genes in the group}'] +
                          [str(int(Ai.loc[g, 'n_genes'])) for g in GCOLS]) + r' \\')

b_lines = []
Bi = B.set_index('predictor')
r1 = Bi.loc['Ridge (UNI, local), scale 1']
b_lines.append(' & '.join(['Ridge (UNI, local)', '1'] + [f'{r1[g]:.3f}' for g in GCOLS]) + r' \\')
b_lines.append(r'\midrule')
for m in MODELS + ['Mean of 8 models']:
    r = Bi.loc[m]
    sc = '' if m == 'Mean of 8 models' else str(int(r.scale))
    if m == 'Mean of 8 models':
        b_lines.append(r'\midrule')
    b_lines.append(' & '.join([m, sc] + [f"{r[g]:.3f} ({r['ridge_' + g]:.3f})" for g in GCOLS]) + r' \\')

ninv = ', '.join(f'{P} {int(N.set_index("patient").loc[P, "n_invasive"])}' for P in PAT)
tex = r"""\begin{table}[p]
\centering
\small
\caption{\textbf{Programme expression in tumour and non-tumour regions, and prediction within invasive cancer.}
Computed on the annotated section of each patient. Programme groups as in Fig.~3 of the main text: immune/stromal
(allograft rejection, interferon-$\gamma$ and interferon-$\alpha$ responses, inflammatory response, IL6--JAK--STAT3
signalling, complement, epithelial--mesenchymal transition, angiogenesis, coagulation), growth/metabolism (MYC targets
V1, mTORC1 signalling, cholesterol homeostasis) and proliferation (E2F targets, G2M checkpoint).
\textbf{(a)} Difference in measured expression between tumour (invasive cancer and cancer in situ) and non-tumour
spots (immune infiltrate, breast glands, connective and adipose tissue; undetermined spots excluded), on $\ln$ CPM
over the panel (scale~1). For each gene, the difference in means was divided by the gene's standard deviation over
the section's labelled spots; each cell gives the median over the group's genes. Positive values indicate higher
expression in tumour. For each gene, its direction is the sign of its mean difference over the eight patients, and
the last row but one gives the median over genes of the number of patients sharing that direction. The sign test
asks whether the group's median difference was positive in more patients than expected by chance.
\textbf{(b)} Per-gene PCC within invasive-cancer spots only (n = """ + ninv + r"""), averaged over patients, median over
the group's genes. Each model and the ridge regression on UNI features in parentheses were scored on the model's
expression scale; the first row gives ridge on scale~1. Mean of 8 models, per-gene PCC averaged over the eight models
(and over their ridge baselines) before taking the median. The region mean is constant within a region, so it has no
within-region PCC.}
\label{tab:regions}
\vspace{0.5em}
\textbf{(a)}\\[0.3em]
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}llrrcccc@{}}
\toprule
 & & \multicolumn{2}{c}{Spots} & \multicolumn{4}{c}{Standardised difference, tumour $-$ non-tumour} \\
\cmidrule(lr){3-4}\cmidrule(l){5-8}
Patient & Section & Tumour & Non-tumour & Immune/stromal & Growth/metabolism & Proliferation & Whole panel \\
\midrule
""" + '\n'.join(a_lines) + r"""
\bottomrule
\end{tabular}}

\vspace{1.2em}
\textbf{(b)}\\[0.3em]
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lccccc@{}}
\toprule
 & & \multicolumn{4}{c}{PCC within invasive cancer, model (ridge on the same scale)} \\
\cmidrule(l){3-6}
Predictor & Scale & Immune/stromal & Growth/metabolism & Proliferation & Whole panel \\
\midrule
""" + '\n'.join(b_lines) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
open(f'{TEX}/tableS_regions.tex', 'w').write(tex)
print('wrote', f'{TEX}/tableS_regions.tex')
