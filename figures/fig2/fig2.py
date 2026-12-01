"""Fig 2 - Most genes are not predicted better than an image-based baseline.

One column per baseline (the Fig 1 ladder: train mean -> region mean -> ridge local -> ridge context).
  a  median per-gene delta PCC (deep model - baseline), bar = IQR
  b  held-out patients won (tiles: patient x model); train mean only, |model mean PCC| < 0.005 is a tie
  c  genes won (%), one bar per model
  d  genes won by k of the 8 models

Inputs (read only): results_4_models/baseline_figs/scripts/pcc_all.csv, pcc_ann.csv (build_plot_data.py),
                    results_4_models/baseline_figs/baseline_tests.csv (patient-level BH-adjusted P).
Definitions: per-gene PCC over the held-out patient's spots (sections pooled); gene value = mean over folds
where both sides are defined; patient value = mean over genes; train mean PCC := 0; region mean compared on
the 8 annotated sections only. Each model and its baselines are on that model's training scale.

This script draws the final figure, fig2_v10 (text +2 pt as Fig 3 v5; model names at their original 6.5 / 5.8 pt), with the hand polish of the earlier
fig2_v8.pptx built in: bold shared x labels, "model - baseline" wording, d's title closer to its plot.

Run:  python3 fig2.py          -> fig2_v10.{png,pdf,svg}, fig2_source_data.xlsx, fig2_gene_wins.csv
      python3 fig2.py --pptx   -> also fig2_v10.pptx (editable, native shapes)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import figstyle as fs                                     # noqa: E402
from paper_theme import MODEL_ORDER, MODEL_COLORS, BASELINE_COLORS, INDIGO   # noqa: E402

V = 'v10'         # v10 = v9 (text +2 pt, v8 polish built in) with the model names back at their original size
NAME_ROW, NAME_ROT = 6.5, 5.8   # model names: rows in a, rotated under b and c (original sizes)
BUMP = 2.0
fs.LETTER, fs.TITLE, fs.LABEL, fs.SMALL, fs.TINY = (v + BUMP for v in (fs.LETTER, fs.TITLE, fs.LABEL, fs.SMALL, fs.TINY))
fs.TIERS = (fs.LETTER, fs.TITLE, fs.LABEL, fs.SMALL, fs.TINY)

D = Path('/Users/yifei/Documents/science/results_4_models/baseline_figs')
S = D / 'scripts'

BASELINES = [  # (name in figure, comparator key in the tidy tables, table)
    ('Train mean', None, 'all'),
    ('Region mean', 'Region mean', 'ann'),
    ('Ridge (local)', 'Ridge local', 'all'),
    ('Ridge (context)', 'Ridge + context', 'all'),
]


# ---------------------------------------------------------------- source tables
def collect():
    tabs = {'all': pd.read_csv(S / 'pcc_all.csv'), 'ann': pd.read_csv(S / 'pcc_ann.csv')}
    tests = pd.read_csv(D / 'baseline_tests.csv')
    genes, patients = [], []
    for name, key, t in BASELINES:
        df = tabs[t]
        m = df[df.comparator == 'Model'][['model', 'patient', 'gene', 'pcc']].rename(columns={'pcc': 'model_pcc'})
        if key is None:
            p = m.assign(baseline_pcc=0.0)
        else:
            b = df[df.comparator == key][['model', 'patient', 'gene', 'pcc']].rename(columns={'pcc': 'baseline_pcc'})
            p = m.merge(b, on=['model', 'patient', 'gene'])
        p = p.dropna(subset=['model_pcc', 'baseline_pcc']).assign(baseline=name)
        p['delta'] = p.model_pcc - p.baseline_pcc
        g = (p.groupby(['baseline', 'model', 'gene'])
              .agg(model_pcc=('model_pcc', 'mean'), baseline_pcc=('baseline_pcc', 'mean'),
                   n_folds=('delta', 'size'), folds_won=('delta', lambda x: int((x > 0).sum())))
              .reset_index())
        g['delta'] = g.model_pcc - g.baseline_pcc
        g['won'] = g.delta > 0
        genes.append(g)
        pp = p.groupby(['baseline', 'model', 'patient'])[['model_pcc', 'baseline_pcc']].mean().reset_index()
        pp['won'] = pp.model_pcc > pp.baseline_pcc
        patients.append(pp)
    genes, patients = pd.concat(genes), pd.concat(patients)

    # panel a: per-gene delta, plus the % of genes won per model
    a_sum = genes.groupby(['baseline', 'model']).agg(n_genes=('won', 'size'), genes_won=('won', 'mean'),
                                                     median_delta=('delta', 'median')).reset_index()
    # panel b: patients won, with the patient-level test from baseline_tests.csv
    b = patients.groupby(['baseline', 'model']).agg(patients_won=('won', 'sum'),
                                                    n_patients=('won', 'size')).reset_index()
    b = b.merge(tests[['baseline', 'model', 'patients_won', 'p_patient_BH', 'genes_won']]
                .rename(columns={'patients_won': '_check', 'genes_won': '_check_g'}), on=['baseline', 'model'])
    assert (b.patients_won == b._check).all(), 'patients won disagree with baseline_tests.csv'
    chk = a_sum.merge(b[['baseline', 'model', '_check_g']], on=['baseline', 'model'])
    assert np.allclose(chk.genes_won, chk._check_g), 'genes won disagree with baseline_tests.csv'
    b = b.drop(columns=['_check', '_check_g'])
    # panel c: per gene, how many of the 8 models beat the baseline
    wide = genes.pivot_table(index=['baseline', 'gene'], columns='model', values='won', aggfunc='first')
    wide = wide.reindex(columns=MODEL_ORDER)
    gw = wide.reset_index()
    gw['n_models_scored'] = wide.notna().sum(axis=1).values
    gw['n_models_won'] = wide.astype('boolean').fillna(False).astype(bool).sum(axis=1).values
    c = (gw.groupby(['baseline', 'n_models_won']).size().rename('n_genes').reset_index())
    c = (pd.MultiIndex.from_product([[n for n, _, _ in BASELINES], range(9)], names=['baseline', 'n_models_won'])
         .to_frame(index=False).merge(c, how='left').fillna({'n_genes': 0}))
    c['n_genes'] = c.n_genes.astype(int)
    return genes, a_sum, b, c, gw




TIE = {'Train mean': 0.005}
WIN, LOSS, TIEC = INDIGO, '#9A9CAD', '#E4E5EA'
PAT = list('ABCDEFGH')


def patient_table(tests):
    """Per (baseline, model, patient): gene-mean PCC of both sides, and win / tie / loss."""
    tabs = {'all': pd.read_csv(S / 'pcc_all.csv'), 'ann': pd.read_csv(S / 'pcc_ann.csv')}
    out = []
    for name, key, t in BASELINES:
        df = tabs[t]
        m = df[df.comparator == 'Model'][['model', 'patient', 'gene', 'pcc']].rename(columns={'pcc': 'model_pcc'})
        if key is None:
            p = m.assign(baseline_pcc=0.0)
        else:
            b = df[df.comparator == key][['model', 'patient', 'gene', 'pcc']].rename(columns={'pcc': 'baseline_pcc'})
            p = m.merge(b, on=['model', 'patient', 'gene'])
        p = p.dropna(subset=['model_pcc', 'baseline_pcc'])
        pp = p.groupby(['model', 'patient'])[['model_pcc', 'baseline_pcc']].mean().reset_index().assign(baseline=name)
        d = pp.model_pcc - pp.baseline_pcc
        pp['result'] = np.where(d.abs() < TIE.get(name, 0), 'tie', np.where(d > 0, 'win', 'loss'))
        out.append(pp)
    pt = pd.concat(out)
    hdr = (pt.groupby(['baseline', 'model']).result.value_counts().unstack(fill_value=0).reset_index()
             .merge(tests[['baseline', 'model', 'patients_won', 'p_patient_BH']], on=['baseline', 'model']))
    return pt, hdr



NM = len(MODEL_ORDER)
NAMES = [n for n, _, _ in BASELINES]


def nature_theme():
    fs.apply()
    fs.INK, fs.REF, fs.REF_LW = 'black', '#8C8C8C', .5
    plt.rcParams.update({'text.color': 'black', 'axes.edgecolor': 'black', 'axes.labelcolor': 'black',
                         'xtick.color': 'black', 'ytick.color': 'black', 'axes.linewidth': .5,
                         'xtick.major.width': .5, 'ytick.major.width': .5, 'xtick.major.size': 2,
                         'ytick.major.size': 2, 'xtick.labelsize': fs.SMALL, 'ytick.labelsize': fs.SMALL,
                         'axes.labelsize': fs.LABEL, 'axes.labelpad': 1.5, 'xtick.major.pad': 1.5,
                         'ytick.major.pad': 1.5})


def model_rows(ax, show):
    """Models as rows (top to bottom in MODEL_ORDER); names only in the first column."""
    ax.set_ylim(NM - .5, -.5)
    ax.set_yticks(range(NM), MODEL_ORDER if show else [])
    ax.tick_params(axis='y', length=0, labelsize=NAME_ROW, pad=2)
    ax.spines['left'].set_visible(False)


def draw(genes, a_sum, c, pt, hdr):
    nature_theme()
    fig = fs.figure(180, 161)
    xs, w = fs.grid(23, 155, 4, 5)

    def title(y, s, l):
        fs.letter(fig, 1.5, y, l)
        fs.text(fig, 6.7, y + .35, s, size=fs.TITLE, va='top', fontweight='bold')

    # column heads, once
    for n, x in zip(NAMES, xs):
        fs.text(fig, x + w / 2, 7.6, n, size=fs.TITLE, ha='center', va='bottom')
        fs.hline(fig, x, x + w, 8.5, color='black', lw=.5)

    # ---- a
    Y = 9
    title(Y - 6.5, 'ΔPCC per gene', 'a')
    for i, (n, x) in enumerate(zip(NAMES, xs)):
        ax = fs.axes(fig, x, Y + 2, w, 26)
        fs.ref_line(ax, x=0)
        for j, m in enumerate(MODEL_ORDER):
            d = genes[(genes.baseline == n) & (genes.model == m)].delta.values
            q1, med, q3 = np.percentile(d, [25, 50, 75])
            ax.plot([q1, q3], [j, j], color=MODEL_COLORS[m], lw=1.0, solid_capstyle='butt')
            ax.plot(med, j, 'o', ms=2.6, mfc=MODEL_COLORS[m], mec='white', mew=.4, zorder=4)
        model_rows(ax, i == 0)
        ax.set_xlim(-.1, .17)
        ax.set_xticks([-.1, 0, .1], [fs.fmt(t, 1) for t in [-.1, 0, .1]])

    # ---- c: genes won, vertical bars (models as columns)
    Y = 91
    title(Y, 'Genes won', 'c')
    for i, (n, x) in enumerate(zip(NAMES, xs)):
        ax = fs.axes(fig, x, Y + 6, w, 20)
        fs.ref_line(ax, y=50)
        for j, m in enumerate(MODEL_ORDER):
            won = 100 * a_sum[(a_sum.baseline == n) & (a_sum.model == m)].genes_won.iloc[0]
            ax.bar(j, won, width=.7, color=MODEL_COLORS[m], zorder=2)
            ax.text(j, won + 2.5, f'{won:.0f}', ha='center', va='bottom', fontsize=6.5)   # +1.3 pt: wider would merge neighbours
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 50, 100], ['0', '50', '100'] if i == 0 else [])
        fs.category_axis(ax, MODEL_ORDER)
        ax.tick_params(axis='x', labelsize=NAME_ROT)
        if i == 0:
            ax.set_ylabel('Genes won (%)')

    # ---- b: patients won, tiles (models as columns, patients as rows)
    Y = 48.5
    title(Y, 'Patients won', 'b')
    for i, (n, x) in enumerate(zip(NAMES, xs)):
        ax = fs.axes(fig, x, Y + 6, w, 24)
        for j, m in enumerate(MODEL_ORDER):
            for k, P in enumerate(PAT):
                r = pt[(pt.baseline == n) & (pt.model == m) & (pt.patient == P)].result.iloc[0]
                ax.add_patch(Rectangle((j - .45, k - .43), .9, .86, lw=0,
                                       fc={'win': WIN, 'loss': LOSS, 'tie': TIEC}[r]))
        ax.set_xlim(-.5, len(MODEL_ORDER) - .5); ax.set_ylim(len(PAT) - .5, -.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_yticks(range(len(PAT)), PAT if i == 0 else [])
        ax.tick_params(axis='y', length=0, labelsize=fs.TINY, pad=1.5)
        fs.category_axis(ax, MODEL_ORDER)
        ax.tick_params(axis='x', labelsize=NAME_ROT)
        ax.tick_params(axis='x', length=0)
        if i == 0:
            ax.set_ylabel('Held-out patient')
    fs.key_row(fig, 44, Y + 1.9, [(fs.glyph_box(WIN), 'Model wins'), (fs.glyph_box(LOSS), 'Baseline wins'),
                                  (fs.glyph_box(TIEC), 'Tie')], size=fs.SMALL)

    # ---- d
    Y = 130.2
    title(Y, 'Genes won by k of 8 models', 'd')
    ymax = c.n_genes.max()
    for i, (n, x) in enumerate(zip(NAMES, xs)):
        ax = fs.axes(fig, x, Y + 5, w, 17)
        cc = c[c.baseline == n]
        col = BASELINE_COLORS[n]
        ax.bar(cc.n_models_won, cc.n_genes, width=.75, color=col, edgecolor=fs.mix(col, 'black', .3), lw=.3)
        ax.set_xlim(-.7, 8.7); ax.set_ylim(0, ymax * 1.05)
        ax.set_yticks([0, 300, 600], ['0', '300', '600'] if i == 0 else [])
        ax.set_xticks(range(9), [str(k) if k % 2 == 0 else '' for k in range(9)])
        if i == 0:
            ax.set_ylabel('Genes')
    # one x label per row, centred under the four columns (Nature: label a shared axis once)
    cx = (xs[0] + xs[-1] + w) / 2
    for y, s in [(41.2, 'ΔPCC (model − baseline)'), (156.9, 'Models winning (k)')]:   # bold, as polished in v8
        fs.text(fig, cx, y, s, size=fs.LABEL, ha='center', va='top', fontweight='bold')
    return fig


def main(pptx=False):
    genes, a_sum, b, c, gw = collect()
    pt, hdr = patient_table(pd.read_csv(D / 'baseline_tests.csv'))
    fig = draw(genes, a_sum, c, pt, hdr)
    fs.save(fig, HERE / f'fig2_{V}')
    a_tab = (genes.groupby(['baseline', 'model']).delta.describe(percentiles=[.25, .5, .75]).reset_index())
    notes = {
        'a': 'Per-gene delta PCC = mean over folds of (deep model PCC - baseline PCC): median and IQR over '
             '831-833 genes per model. Region mean on the 8 annotated sections.',
        'b': 'Per held-out patient, gene-mean PCC of model and baseline. result: win / loss / tie (train mean only: '
             '|model mean PCC| < 0.005). Header sheet: p_patient_BH = paired two-sided Wilcoxon over 8 patients, '
             'BH over the 8 models within each baseline.',
        'c': 'genes_won = share of genes with delta PCC > 0.',
        'd': 'For each gene, the number of the 8 deep models with delta PCC > 0 against this baseline.',
    }
    fs.write_source_data({'a': a_tab, 'a_per_gene': genes, 'b': pt, 'b_header': hdr, 'c': a_sum, 'd': c},
                         HERE / 'fig2_source_data.xlsx', notes)
    gw.to_csv(HERE / 'fig2_gene_wins.csv', index=False)   # per gene x baseline: which models win -> Fig 3
    if pptx:
        from mpl2pptx import save_pptx
        from paper_theme import apply_pptx_theme
        fig = draw(genes, a_sum, c, pt, hdr)
        print('wrote', save_pptx(fig, str(HERE / f'fig2_{V}.pptx'), theme=apply_pptx_theme))


if __name__ == '__main__':
    main(pptx='--pptx' in sys.argv)
