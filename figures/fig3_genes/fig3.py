"""New Fig 3 - Which genes are predicted: immune and stromal programmes and HER2 markers, not proliferation.

Agreed figure order 2026-11-23 (see paper_figure_plan.md); existing panels only, rearranged from old Fig 4:
  a  Hallmark programmes, deep models vs region mean (rank-biserial, FDR < 0.05)        (old Fig 4a)
  b  the same vs ridge on UNI (local)                                                   (old Fig 4b)
  c  HER2 marker genes, per model                                                       (old Fig 4d, bars)

Inputs: ../fig4/fig4_gene_sets.csv and baseline_figs/{region_mean,ridge_local}_genes/enrichment_msigdb_rank.csv.
Style as Figs 2-5: text +2 pt, model and programme names at their original size.
Run:  python3 fig3.py [--pptx]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import figstyle as fs                                      # noqa: E402
from paper_theme import MODEL_ORDER, MODEL_COLORS, INDIGO  # noqa: E402

V = 'v3'                                    # v3: British spelling of Hallmark labels
BUMP = 2.0
fs.LETTER, fs.TITLE, fs.LABEL, fs.SMALL, fs.TINY = (v + BUMP for v in (fs.LETTER, fs.TITLE, fs.LABEL, fs.SMALL, fs.TINY))
fs.TIERS = (fs.LETTER, fs.TITLE, fs.LABEL, fs.SMALL, fs.TINY)
NAME_ROW, NOTE = 6.5, 5.8
TERM, GENE_EX = 5.5, 5.0

OLD4 = HERE.parent / 'fig4'
BF = Path('/Users/yifei/Documents/science/results_4_models/baseline_figs')
WIN, LOSS = INDIGO, '#9A9CAD'
MARKERS = ['ERBB2', 'GRB7', 'GPR160', 'FGFR4', 'TMEM45B']


def nature_theme():
    fs.apply()
    fs.INK, fs.REF, fs.REF_LW = 'black', '#8C8C8C', .5
    plt.rcParams.update({'text.color': 'black', 'axes.edgecolor': 'black', 'axes.labelcolor': 'black',
                         'xtick.color': 'black', 'ytick.color': 'black', 'axes.linewidth': .5,
                         'xtick.major.width': .5, 'ytick.major.width': .5, 'xtick.major.size': 2,
                         'ytick.major.size': 2, 'xtick.labelsize': fs.SMALL, 'ytick.labelsize': fs.SMALL,
                         'axes.labelsize': fs.LABEL, 'axes.labelpad': 1.5, 'xtick.major.pad': 1.5,
                         'ytick.major.pad': 1.5})


def pretty(x):
    x = x.replace('HALLMARK_', '').replace('_', ' ').lower()
    rep = {'myc': 'MYC', 'e2f': 'E2F', 'g2m': 'G2M', 'il6': 'IL6', 'jak': 'JAK', 'stat3': 'STAT3',
           'mtorc1': 'mTORC1', 'v1': 'v1', 'tnfa': 'TNFA', 'nfkb': 'NFkB', 'kras': 'KRAS', 'uv': 'UV',
           'signaling': 'signalling', 'estrogen': 'oestrogen'}           # British spelling, as in the text
    w = [rep.get(t, t) for t in x.split(' ')]
    s = ' '.join(w).replace('epithelial mesenchymal transition', 'epithelial–mesenchymal transition')
    return s if s.startswith('mTORC1') or s[0].isupper() else s[0].upper() + s[1:]


def enrichment(slug):
    r = pd.read_csv(BF / f'{slug}_genes' / 'enrichment_msigdb_rank.csv')
    r = r[(r.coll == 'Hallmark') & (r.p_bh < .05)].copy()
    r['term'] = r.gs_name.map(pretty)
    r['genes'] = r.top_genes.str.split(';').map(lambda g: ', '.join(g[:3]) if len(', '.join(g[:3])) <= 19 else ', '.join(g[:2]))
    return r.sort_values('rank_biserial', ascending=False).reset_index(drop=True)


def draw():
    nature_theme()
    gs = pd.read_csv(OLD4 / 'fig4_gene_sets.csv')
    fig = fs.figure(180, 98)

    def title(x, y, l, s):
        fs.letter(fig, x, y, l)
        fs.text(fig, x + 5.2, y + .35, s, size=fs.TITLE, va='top', fontweight='bold')

    # ---- a, b: programmes (as old Fig 4 a, b)
    def enrich_panel(slug, x0, ax_x, ax_w, letter, ttl, left_lab, right_lab):
        e = enrichment(slug)
        title(x0, 3, letter, ttl)
        h = 3.0 * len(e)
        ax = fs.axes(fig, ax_x, 14, ax_w, h)
        for i, r in e.iterrows():
            v = r.rank_biserial
            ax.barh(i, v, height=.66, color=WIN if v > 0 else LOSS, lw=0)
            ax.text(-.04 if v > 0 else .04, i, r.genes, ha='right' if v > 0 else 'left', va='center',
                    fontsize=GENE_EX, style='italic', color='#8C8C8C')
        ax.axvline(0, color='black', lw=.5)
        ax.set_ylim(len(e) - .5, -.5)
        ax.set_yticks(range(len(e)), e.term); ax.tick_params(axis='y', length=0, labelsize=TERM)
        ax.spines['left'].set_visible(False)
        ax.set_xlim(-1, 1); ax.set_xticks([-1, -.5, 0, .5, 1], ['−1', '−0.5', '0', '0.5', '1'])
        ax.set_xlabel('Effect size (rank-biserial)', fontweight='bold')
        fs.text(fig, ax_x + ax_w * .25, 12.6, left_lab, size=NOTE, ha='center', va='bottom', color=LOSS,
                fontweight='bold')
        fs.text(fig, ax_x + ax_w * .75, 12.6, right_lab, size=NOTE, ha='center', va='bottom', color=WIN,
                fontweight='bold')
        return h

    h_a = enrich_panel('region_mean', 1.5, 38, 50, 'a', 'Programmes: models vs region mean',
                       '← region mean better', 'models better →')
    h_b = enrich_panel('ridge_local', 92, 128, 50, 'b', 'Programmes: models vs ridge (UNI)',
                       '← further behind ridge', 'closer to ridge →')

    # ---- c: HER2 marker genes (as old Fig 4d, bars), in the space under b
    Y = 14 + h_b + 13
    title(92, Y, 'c', 'HER2 marker genes')
    sub = gs[gs.gene.isin(MARKERS)].pivot(index='gene', columns='model', values='pcc').reindex(index=MARKERS,
                                                                                                columns=MODEL_ORDER)
    ax = fs.axes(fig, 106, Y + 12, 72, 24)
    bw = .1
    for j, m in enumerate(MODEL_ORDER):
        ax.bar(np.arange(len(MARKERS)) + (j - 3.5) * bw, sub[m].values, width=bw, color=MODEL_COLORS[m], lw=0)
    ax.axhline(0, color='black', lw=.5)
    ax.set_xticks(range(len(MARKERS)), MARKERS); ax.tick_params(axis='x', length=0, labelsize=NAME_ROW)
    for t in ax.get_xticklabels():
        t.set_style('italic')
    ax.set_ylim(-.05, .5); ax.set_yticks([0, .2, .4], ['0', '0.2', '0.4'])
    ax.set_ylabel('PCC')
    fs.key_row(fig, 106, Y + 7.0, [(fs.glyph_box(MODEL_COLORS[m]), m) for m in MODEL_ORDER[:4]], size=NOTE, gap=1.4)
    fs.key_row(fig, 106, Y + 9.6, [(fs.glyph_box(MODEL_COLORS[m]), m) for m in MODEL_ORDER[4:]], size=NOTE, gap=1.4)
    return fig


def main():
    fs.save(draw(), HERE / f'fig3_{V}')
    if '--pptx' in sys.argv:
        from mpl2pptx import save_pptx
        from paper_theme import apply_pptx_theme
        print('wrote', save_pptx(draw(), str(HERE / f'fig3_{V}.pptx'), theme=apply_pptx_theme))


if __name__ == '__main__':
    main()
