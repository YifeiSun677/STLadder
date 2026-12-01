"""Supplementary Tables S1 and S2 as LaTeX, from the same result files that Figs 2 and 3 read.

  tableS1_pcc.tex       (a) per-gene PCC of each model and its baselines, on the model's own scale
                        (b) Wilcoxon signed-rank P values, gene level and patient level, BH within baseline
  tableS2_hallmark.tex  all 42 tested Hallmark sets: deep models vs region mean and vs local ridge (UNI)

Inputs
  results_4_models/baseline_figs/scripts/pcc_all.csv   model, ridge local, ridge + context; all 36 sections
  results_4_models/baseline_figs/scripts/pcc_ann.csv   model, region mean; the 8 annotated sections
  results_4_models/baseline_figs/baseline_tests.csv    Wilcoxon tests behind Fig 2
  results_4_models/baseline_figs/{region_mean,ridge_local}_genes/{_full,enrichment_msigdb_rank}.csv   Fig 3
  hallmark_panel_map.csv                               from hallmark_panel_map.R
Run from supplementary_src/:  python3 build_tables.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TEX = HERE.parent / 'supplementary'   # LaTeX tables for Overleaf
BF = HERE.parent / 'results_4_models' / 'baseline_figs'
MODELS = ['HisToGene', 'Hist2ST', 'ST-Net', 'DeepPT', 'BLEEP', 'TRIPLEX', 'Path2Space', 'STFlow']
SCALE_NO = {'cpm_panel_ln': 1, 'cp10k_panel_log10': 2, 'cp10k_full_log10': 3, 'mediannorm_panel_ln': 4,
            'stnet_lognorm': 5}                                         # numbering of Table 1 in the main text
BASELINES = ['Train mean', 'Region mean', 'Ridge (local)', 'Ridge (context)']


def per_gene(df):
    """Per-gene PCC = mean over the folds in which it is defined (Eq. pcc_gene)."""
    return df.dropna(subset=['pcc']).groupby('gene').pcc.mean()


def miqr(s):
    q1, m, q3 = np.percentile(s, [25, 50, 75])
    return f'{num(m)} ({num(q1)} to {num(q3)})'


def num(x):
    """3 decimals with a typeset minus sign."""
    return f'{x:.3f}'.replace('-', '$-$')


def fmt_p(p):
    if p < 1e-15:
        return '$<10^{-15}$'
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        return f'${p / 10 ** e:.1f}\\times10^{{{e}}}$'
    return f'{p:.3f}'


def table_s1():
    a = pd.read_csv(BF / 'scripts' / 'pcc_all.csv')
    b = pd.read_csv(BF / 'scripts' / 'pcc_ann.csv')
    t = pd.read_csv(BF / 'baseline_tests.csv')
    rows_a, rows_b = [], []
    for m in MODELS:
        d, e = a[a.model == m], b[b.model == m]
        scale = SCALE_NO[d.scale.iloc[0]]
        mod = per_gene(d[d.comparator == 'Model'])
        neg = mod[mod < 0]
        rows_a.append(' & '.join([m, str(scale), miqr(mod),
                                  miqr(per_gene(d[d.comparator == 'Ridge local'])),
                                  miqr(per_gene(d[d.comparator == 'Ridge + context'])),
                                  miqr(per_gene(e[e.comparator == 'Model'])),
                                  miqr(per_gene(e[e.comparator == 'Region mean'])),
                                  f'{len(neg)}', num(neg.median())]) + r' \\')
        cells = [m]
        for bl in BASELINES:
            r = t[(t.baseline == bl) & (t.model == m)].iloc[0]
            cells += [fmt_p(r.p_gene_BH), fmt_p(r.p_patient_BH)]
        rows_b.append(' & '.join(cells) + r' \\')

    tex = r"""\begin{table}[p]
\centering
\small
\caption{\textbf{Accuracy of each model and its baselines, and paired tests.}
\textbf{(a)} Per-gene PCC between predicted and measured expression, computed over all spots of the held-out patient and averaged over the eight folds (Methods, Performance metric), shown as median (interquartile range) across the 833 genes (832 for TRIPLEX, whose PCC was undefined for one gene). Each model and its baselines were fitted and scored on the expression scale on which that model was trained (Scale, numbered as in Table~1 of the main text), so models that share a scale share the same baseline values. The train mean has PCC $=0$ by definition and is not shown. Left, all 36 sections; middle, the eight annotated sections (A1, B1, C1, D1, E1, F1, G2, H1), on which the region mean is evaluated; right, the number of genes whose per-gene PCC is below 0 and their median PCC.
\textbf{(b)} Two-sided paired Wilcoxon signed-rank tests of each model against each baseline (Fig.~2 of the main text): across genes, on per-gene PCC; and across the eight held-out patients, on each patient's mean PCC over genes (exact test; smallest possible $P = 0.0078$). $P$ values are Benjamini--Hochberg corrected over the eight models within each baseline.}
\label{tab:pcc}
\vspace{0.5em}
\textbf{(a)}\\[0.3em]
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}llccccccc@{}}
\toprule
 & & \multicolumn{3}{c}{All sections} & \multicolumn{2}{c}{Annotated sections} & \multicolumn{2}{c}{Genes with PCC $<0$} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}
Model & Scale & Model & Ridge (local) & Ridge (context) & Model & Region mean & $n$ & Median PCC \\
\midrule
""" + '\n'.join(rows_a) + r"""
\bottomrule
\end{tabular}}

\vspace{1.2em}
\textbf{(b)}\\[0.3em]
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & \multicolumn{2}{c}{Train mean} & \multicolumn{2}{c}{Region mean} & \multicolumn{2}{c}{Ridge (local)} & \multicolumn{2}{c}{Ridge (context)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}
Model & Genes & Patients & Genes & Patients & Genes & Patients & Genes & Patients \\
\midrule
""" + '\n'.join(rows_b) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    (TEX / 'tableS1_pcc.tex').write_text(tex)


def pretty(name):
    rep = {'myc': 'MYC', 'e2f': 'E2F', 'g2m': 'G2M', 'il6': 'IL6', 'jak': 'JAK', 'stat3': 'STAT3',
           'mtorc1': 'mTORC1', 'tnfa': 'TNFA', 'nfkb': 'NF-$\\kappa$B', 'kras': 'KRAS', 'uv': 'UV', 'dn': 'down',
           'il2': 'IL2', 'stat5': 'STAT5', 'pi3k': 'PI3K', 'akt': 'AKT', 'mtor': 'mTOR', 'dna': 'DNA',
           'p53': 'p53', 'v1': 'v1', 'v2': 'v2', 'tgf': 'TGF', 'beta': '$\\beta$',
           'signaling': 'signalling', 'estrogen': 'oestrogen'}   # British spelling, as in the text
    w = [rep.get(t, t) for t in name.replace('HALLMARK_', '').lower().split('_')]
    s = ' '.join(w).replace('epithelial mesenchymal', 'epithelial--mesenchymal').replace('interferon gamma',
                                                                                         'interferon-$\\gamma$')
    s = s.replace('interferon alpha', 'interferon-$\\alpha$')
    return s if s[0].isupper() or s.startswith('mTORC1') or s.startswith('p53') else s[0].upper() + s[1:]


def table_s2():
    mp = pd.read_csv(HERE / 'hallmark_panel_map.csv')
    parts = {}
    for slug in ['region_mean', 'ridge_local']:
        full = pd.read_csv(BF / f'{slug}_genes' / '_full.csv').set_index('gene')
        r = pd.read_csv(BF / f'{slug}_genes' / 'enrichment_msigdb_rank.csv')
        r = r[r.coll == 'Hallmark'].set_index('gs_name')
        rows = {}
        for gs, x in r.iterrows():
            genes = mp[mp.gs_name == gs].gene
            assert len(genes) == x.n_set, gs
            f = full.loc[genes]
            rows[gs] = dict(n=int(x.n_set), rrb=x.rank_biserial, fdr=x.p_bh,
                            pm=f.mean_model_pcc.median(), pb=f.mean_baseline_pcc.median())
        parts[slug] = pd.DataFrame(rows).T
    rm, rl = parts['region_mean'], parts['ridge_local']
    assert set(rm.index) == set(rl.index) and (rm.n == rl.loc[rm.index].n).all()

    def cells(x):
        f = f'{x.fdr:.3f}' if x.fdr >= 0.001 else fmt_p(x.fdr)
        f = f'{{\\boldmath\\bfseries {f}}}' if x.fdr < 0.05 else f
        return [f'{x.rrb:+.2f}'.replace('+', '$+$').replace('-', '$-$'), f, f'{x.pm:.3f}', f'{x.pb:.3f}']

    order = sorted(rm.index, key=lambda g: pretty(g).lower())
    body = [' & '.join([pretty(g), str(int(rm.loc[g].n))] + cells(rm.loc[g]) + cells(rl.loc[g])) + r' \\'
            for g in order]
    tex = r"""\begin{table}[p]
\centering
\small
\caption{\textbf{Hallmark programmes: deep models against the region mean and against local ridge.}
All 42 Hallmark gene sets~\citep{liberzon2015} with 5--300 genes in the 833-gene panel ($n$, number of panel genes in the set). For each gene, $\Delta_g$ is the per-gene PCC averaged over the eight deep models minus that of the baseline, each baseline fitted on the corresponding model's scale (Methods, Hallmark programme analysis). $r_{\mathrm{rb}}$, rank-biserial effect size of a two-sided Wilcoxon rank-sum test of $\Delta_g$ for genes in the set against the rest of the panel, a test of relative enrichment: a set can rank below the rest of the panel while still improving in absolute terms; positive values mean the models gain more over the baseline, or fall less far behind it, on the set than on the rest of the panel. FDR, Benjamini--Hochberg corrected across the 42 sets within each baseline; sets with FDR $<0.05$ (bold) are shown in Fig.~3a,b of the main text. PCC, median across the set's genes of the per-gene PCC of the deep models (averaged over the eight models) and of the baseline. The region-mean comparison uses only the eight annotated sections, so model PCCs differ between the two comparisons.}
\label{tab:hallmark}
\vspace{0.5em}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lrcccccccc@{}}
\toprule
 & & \multicolumn{4}{c}{Deep models vs region mean} & \multicolumn{4}{c}{Deep models vs local ridge (UNI)} \\
\cmidrule(lr){3-6}\cmidrule(l){7-10}
Hallmark gene set & $n$ & $r_{\mathrm{rb}}$ & FDR & PCC, models & PCC, region mean & $r_{\mathrm{rb}}$ & FDR & PCC, models & PCC, ridge \\
\midrule
""" + '\n'.join(body) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    (TEX / 'tableS2_hallmark.tex').write_text(tex)


if __name__ == '__main__':
    table_s1()
    table_s2()
    print('wrote tableS1_pcc.tex, tableS2_hallmark.tex')
