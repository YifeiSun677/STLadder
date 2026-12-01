"""Supplementary table: STFlow trained with its original target and prior (sensitivity analysis).

Paper's STFlow  stflow_lopo_833_normtarget_e20: ln(1 + CP10k over the panel), Gaussian prior, 20 epochs.
Original setup  stflow_lopo_833_hest112_e90:   ln(1 + raw counts), ZINB prior, fixed 90 epochs, last epoch.
The original-setup predictions are scored (i) on scale 2, after converting predictions and truth to panel CP10k
(common_truth/stflow_cp10k.py, mode 'cp10k_from_raw'), and (ii) on their own ln(1 + raw counts) scale (mode 'raw'),
where sequencing depth stays in the target.
Baselines: ridge on UNI features (STFlow's own encoder) fitted and scored on the same scale; pooled per-gene PCC per
held-out patient, as in the headline (Methods Eqs. pcc, pcc_gene).

Run:  python3 supplementary_src/build_tableS_stflow_original.py
Outputs: supplementary/tableS_stflow_original.csv, supplementary/tableS_stflow_original.tex
"""
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

warnings.filterwarnings('ignore')
SCI = '/Users/yifei/Documents/science'
sys.path.insert(0, f'{SCI}/st_benching')
from ridge.solver import gene_pcc  # noqa: E402

R = f'{SCI}/results_4_models'
OUT = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'supplementary')  # LaTeX tables for Overleaf
PAT = list('ABCDEFGH')


def pooled_from_preds(tag):
    secs = {}
    for f in sorted(glob.glob(f'{R}/ridge/{tag}/fold_*/preds/*.npz')):
        z = np.load(f, allow_pickle=True)
        secs[os.path.basename(f)[:-4]] = (z['pred'], z['truth'], [str(g) for g in z['genes']])
    rows = []
    for P in PAT:
        ks = [k for k in secs if k[0] == P]
        r = gene_pcc(np.vstack([secs[k][0] for k in ks]), np.vstack([secs[k][1] for k in ks]))
        rows.append(pd.DataFrame(dict(patient=P, gene=secs[ks[0]][2], pcc=r)))
    return pd.concat(rows)


def compare(mod, base):
    k = ['patient', 'gene']
    pr = mod[k + ['pcc']].rename(columns={'pcc': 'm'}).merge(base[k + ['pcc']].rename(columns={'pcc': 'b'}), on=k).dropna()
    g = pr.groupby('gene')[['m', 'b']].mean(); d = g.m - g.b
    p = pr.groupby('patient')[['m', 'b']].mean()
    return dict(model_pcc=g.m.median(), base_pcc=g.b.median(), delta=d.median(), genes_won=100 * (d > 0).mean(),
                patients_won=int((p.m > p.b).sum()), p_patients=wilcoxon(p.m, p.b, method='exact').pvalue)


st = pd.read_csv(f'{R}/common_truth/stflow_cp10k_per_gene.csv')
pa = pd.read_csv(f'{R}/baseline_figs/scripts/pcc_all.csv')
ridge2 = {lab: pa[(pa.model == 'STFlow') & (pa.comparator == lab)] for lab in ('Ridge local', 'Ridge + context')}
ridge_raw = pooled_from_preds('ridge_uni_hest112_local_raw_ln')

RUNS = [('This study', 'CP10k over the panel', 'Gaussian', 20, 'cp10k', 2),
        ('Original', 'Raw counts', 'ZINB', 90, 'cp10k_from_raw', 2),
        ('Original', 'Raw counts', 'ZINB', 90, 'raw', 'raw')]
rows = []
for setup, target, prior, ep, mode, scale in RUNS:
    mod = st[st['mode'] == mode]
    bases = ridge2 if scale == 2 else {'Ridge local': ridge_raw}
    for lab, base in bases.items():
        rows.append(dict(setup=setup, target=target, prior=prior, epochs=ep, scored_on=scale, baseline=lab,
                         **compare(mod, base)))
res = pd.DataFrame(rows)
res.to_csv(f'{OUT}/tableS_stflow_original.csv', index=False)
print(res.round(4).to_string())


def fd(x):
    return f'$-{abs(x):.3f}$' if x < 0 else f'${x:.3f}$'


lines = []
for (setup, target, prior, ep, scale), g in res.groupby(['setup', 'target', 'prior', 'epochs', 'scored_on'],
                                                       sort=False):
    loc = g[g.baseline == 'Ridge local'].iloc[0]
    ctx = g[g.baseline == 'Ridge + context']
    sc = '2' if scale == 2 else r'$\ln(1 + c)$'
    cells = [setup, target, prior, str(ep), sc, f'{loc.model_pcc:.3f}', f'{loc.base_pcc:.3f}', fd(loc.delta),
             f'{loc.genes_won:.0f}', f'{loc.patients_won}', f'{loc.p_patients:.3f}']
    if len(ctx):
        c = ctx.iloc[0]
        cells += [fd(c.delta), f'{c.genes_won:.0f}', f'{c.patients_won}']
    else:
        cells += ['---', '---', '---']
    lines.append(' & '.join(cells) + r' \\')

tex = r"""\begin{table}[p]
\centering
\small
\caption{\textbf{STFlow trained with its original target and prior.}
This study, the STFlow run used throughout the paper: trained on $\ln(1 + \mathrm{CP10k})$ over the panel with a Gaussian
prior for 20 epochs (Methods). Original, STFlow trained as in its original implementation, on $\ln(1 + c)$ of raw
counts with a zero-inflated negative binomial (ZINB) prior, for a fixed 90 epochs, scoring the last epoch. Its
predictions were scored on scale~2, after converting predictions and measured expression to counts per 10,000 over
the panel, and on their own $\ln(1 + c)$ scale, on which sequencing depth stays in the target. Ridge regression on
UNI features, STFlow's own encoder, was fitted and scored on the same scale; no context ridge was fitted on
$\ln(1 + c)$. Model and ridge PCC, median over genes of the per-gene PCC (sections of the held-out patient pooled,
averaged over folds). $\Delta$PCC, genes won and patients won as in Fig.~2 of the main text. $P$, two-sided exact
Wilcoxon signed-rank test over the eight patients' mean PCC.}
\label{tab:stflow_original}
\vspace{0.5em}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lllccccccccccc@{}}
\toprule
 & & & & & \multicolumn{6}{c}{Ridge (local)} & \multicolumn{3}{c}{Ridge (context)} \\
\cmidrule(lr){6-11}\cmidrule(l){12-14}
Setup & Target & Prior & Epochs & Scored on & Model PCC & Ridge PCC & $\Delta$PCC & Genes won (\%) & Patients won & $P$
 & $\Delta$PCC & Genes won (\%) & Patients won \\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
open(f'{TEX}/tableS_stflow_original.tex', 'w').write(tex)
print('wrote', f'{TEX}/tableS_stflow_original.tex')
