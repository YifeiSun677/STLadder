"""Supplementary table: headline comparisons with pooled vs within-section PCC.

Pooled (headline, Methods Eq. pcc): per gene, PCC over all spots of the held-out patient, sections pooled.
Within-section (sensitivity): per gene, PCC within each section, then the mean over the patient's sections.
Both are then handled identically: per-gene mean over the folds where model and baseline are both defined,
median Delta PCC across genes, % genes won (Delta > 0), and patients won (patient mean over genes).

Inputs
  results_4_models/baseline_figs/scripts/pcc_all.csv   pooled, model + ridge twins on each model's scale
  figures/fig5/fig5_pcc_section.csv                    per-section PCC of the 8 models (own scale)
  results_4_models/ridge/ridge_uni_hest112_{local,ring1}_{scale}/fold_*/preds/*.npz   ridge per section
Outputs
  supplementary/tableS_within_section.csv, supplementary/tableS_within_section.tex
Run:  python3 supplementary_src/build_tableS_within_section.py
"""
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
SCI = '/Users/yifei/Documents/science'
sys.path.insert(0, f'{SCI}/st_benching')
from ridge.solver import gene_pcc  # noqa: E402

R = f'{SCI}/results_4_models'
OUT = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'supplementary')  # LaTeX tables for Overleaf
MODELS = ['HisToGene', 'Hist2ST', 'ST-Net', 'DeepPT', 'BLEEP', 'TRIPLEX', 'Path2Space', 'STFlow']
# same pairing as results_4_models/baseline_figs/scripts/build_plot_data.py
SCALE = {'TRIPLEX': 'cpm_panel_ln', 'BLEEP': 'cpm_panel_ln', 'STFlow': 'cp10k_panel_log10',
         'HisToGene': 'cp10k_panel_log10', 'DeepPT': 'cp10k_full_log10', 'Path2Space': 'mediannorm_panel_ln',
         'Hist2ST': 'cp10k_panel_log10', 'ST-Net': 'stnet_lognorm'}
SCALE_NO = {'cpm_panel_ln': 1, 'cp10k_panel_log10': 2, 'cp10k_full_log10': 3, 'mediannorm_panel_ln': 4,
            'stnet_lognorm': 5}
BASES = {'Ridge local': 'local', 'Ridge + context': 'ring1'}


def ridge_sections(tag):
    rows = []
    for f in sorted(glob.glob(f'{R}/ridge/{tag}/fold_*/preds/*.npz')):
        z = np.load(f, allow_pickle=True)
        sec = os.path.basename(f)[:-4]
        rows.append(pd.DataFrame(dict(patient=sec[0], section=sec, gene=[str(g) for g in z['genes']],
                                      pcc=gene_pcc(z['pred'].astype(float), z['truth'].astype(float)))))
    return pd.concat(rows)


def within(df):
    """per-section PCC -> per (patient, gene) mean over the patient's sections (NaN-skipping)."""
    return df.groupby(['patient', 'gene'], as_index=False).pcc.mean()


def compare(mod, base):
    """mod, base: (patient, gene, pcc). Returns the three headline measures on common gene-fold pairs."""
    k = ['patient', 'gene']
    pr = mod.rename(columns={'pcc': 'm'})[k + ['m']].merge(base.rename(columns={'pcc': 'b'})[k + ['b']], on=k).dropna()
    g = pr.groupby('gene')[['m', 'b']].mean()
    d = g.m - g.b
    p = pr.groupby('patient')[['m', 'b']].mean()
    return dict(model_pcc=g.m.median(), delta=d.median(), genes_won=100 * (d > 0).mean(),
                patients_won=int((p.m > p.b).sum()))


pooled = pd.read_csv(f'{R}/baseline_figs/scripts/pcc_all.csv')
sec_models = pd.read_csv(f'{SCI}/figures/fig5/fig5_pcc_section.csv')
cache, rows = {}, []
for m in MODELS:
    mod_pool = pooled[(pooled.model == m) & (pooled.comparator == 'Model')]
    mod_within = within(sec_models[sec_models.model == m])
    for bname, ctx in BASES.items():
        tag = f'ridge_uni_hest112_{ctx}_{SCALE[m]}'
        if tag not in cache:
            cache[tag] = within(ridge_sections(tag))
        base_pool = pooled[(pooled.model == m) & (pooled.comparator == bname)]
        for metric, mm, bb in (('pooled', mod_pool, base_pool), ('within', mod_within, cache[tag])):
            rows.append(dict(model=m, scale=SCALE_NO[SCALE[m]], baseline=bname, metric=metric, **compare(mm, bb)))
res = pd.DataFrame(rows)
res.to_csv(f'{OUT}/tableS_within_section.csv', index=False)

# agreement of per-gene Delta between the two definitions, and calls that flip
print(res.pivot_table(index=['model', 'baseline'], columns='metric',
                      values=['delta', 'genes_won', 'patients_won']).round(3).to_string())


# ---------------- LaTeX
def f3(x):
    return f'${x:+.3f}$'.replace('+', '\\phantom{-}') if x >= 0 else f'$-{abs(x):.3f}$'


w = res.pivot_table(index=['model', 'baseline'], columns='metric',
                    values=['model_pcc', 'delta', 'genes_won', 'patients_won'], aggfunc='first')
lines = []
for m in MODELS:
    cells = [m, str(SCALE_NO[SCALE[m]]),
             f"{w.loc[(m, 'Ridge local'), ('model_pcc', 'pooled')]:.3f}",
             f"{w.loc[(m, 'Ridge local'), ('model_pcc', 'within')]:.3f}"]
    for b in BASES:
        r = w.loc[(m, b)]
        cells += [f3(r[('delta', 'pooled')]), f3(r[('delta', 'within')]),
                  f"{r[('genes_won', 'pooled')]:.0f}", f"{r[('genes_won', 'within')]:.0f}",
                  f"{int(r[('patients_won', 'pooled')])}", f"{int(r[('patients_won', 'within')])}"]
    lines.append(' & '.join(cells) + r' \\')

tex = r"""\begin{table}[p]
\centering
\small
\caption{\textbf{Comparisons with ridge regression are unchanged when PCC is computed within sections.}
Pooled, the headline definition: per-gene PCC over all spots of the held-out patient, with the patient's sections
pooled (Methods, Performance metric). Within, PCC computed within each section and averaged over the patient's
sections. Both were then summarised identically: the per-gene PCC was averaged over the folds in which model and
baseline were both defined, and compared as in Fig.~2 of the main text. Model PCC, median over genes of the model's
per-gene PCC. $\Delta$PCC, median over genes of model $-$ baseline. Genes won, percentage of genes with
$\Delta\mathrm{PCC} > 0$. Patients won, number of the eight held-out patients for whom the model's mean PCC over genes
exceeded the baseline's. Each model and its baselines were fitted and scored on the model's expression scale
(Table~1 of the main text). The region mean is not shown: it is evaluated on one annotated section per patient, where
the two definitions coincide.}
\label{tab:within_section}
\vspace{0.5em}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}llcccccccccccc@{}}
\toprule
 & & \multicolumn{2}{c}{Model PCC} & \multicolumn{6}{c}{Ridge (local)} & \multicolumn{6}{c}{Ridge (context)} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-10}\cmidrule(l){11-16}
 & & & & \multicolumn{2}{c}{$\Delta$PCC} & \multicolumn{2}{c}{Genes won (\%)} & \multicolumn{2}{c}{Patients won}
 & \multicolumn{2}{c}{$\Delta$PCC} & \multicolumn{2}{c}{Genes won (\%)} & \multicolumn{2}{c}{Patients won} \\
\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}\cmidrule(lr){13-14}\cmidrule(l){15-16}
Model & Scale & Pooled & Within & Pooled & Within & Pooled & Within & Pooled & Within & Pooled & Within & Pooled & Within & Pooled & Within \\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
tex = tex.replace(r'{@{}llcccccccccccc@{}}', r'{@{}llcccccccccccccc@{}}')
open(f'{TEX}/tableS_within_section.tex', 'w').write(tex)
print('wrote', f'{TEX}/tableS_within_section.tex')
