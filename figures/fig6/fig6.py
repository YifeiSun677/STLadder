"""Fig 6 - Where it breaks: transfer to other subtypes and to bulk RNA-seq.

  a  He et al. 2020: per-gene PCC by subtype (median, IQR), ordered by distance from HER2+; her2st held-out first
  b  subtype marker programmes, each scored in its own subtype(s): HER2 amplicon in HER2+, luminal in LumA/LumB,
     proliferation in LumB/TNBC, basal in TNBC (mean PCC over those sections)
  c  TCGA-BRCA (n = 100): per patient, r across the 833 genes between predicted pseudo-bulk and bulk RNA-seq, minus
     the same r for the her2st average profile (an image-free prediction); % = patients above that baseline
  d  TCGA: share of genes whose prediction correlates positively with bulk across patients, by PAM50 stratum

Data: build_fig6_data.py (He et al.: score_he.py he_all; TCGA: pseudobulk.py / score_tcga.py).
Style as Figs 2-5: text +2 pt, model names at their original size.
Run:  python3 fig6.py [--pptx]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import figstyle as fs                                      # noqa: E402
from paper_theme import MODEL_ORDER, MODEL_COLORS, INDIGO  # noqa: E402

V = 'v5'
BUMP = 2.0
fs.LETTER, fs.TITLE, fs.LABEL, fs.SMALL, fs.TINY = (v + BUMP for v in (fs.LETTER, fs.TITLE, fs.LABEL, fs.SMALL, fs.TINY))
fs.TIERS = (fs.LETTER, fs.TITLE, fs.LABEL, fs.SMALL, fs.TINY)
NAME_ROW, NAME_ROT, NOTE = 6.5, 5.8, 5.8

KEY = {'HisToGene': 'histogene', 'Hist2ST': 'hist2st', 'ST-Net': 'stnet', 'DeepPT': 'deeppt', 'BLEEP': 'bleep',
       'TRIPLEX': 'triplex', 'Path2Space': 'path2space', 'STFlow': 'stflow', 'Ridge (UNI)': 'ridge_uni'}
PRED = MODEL_ORDER + ['Ridge (UNI)']
COL = {**MODEL_COLORS, 'Ridge (UNI)': '#4A4C5A'}
SUB = [('her2st_heldout', 'HER2ST\n(held-out)'), ('HER2_non_luminal', 'HER2+\nnon-luminal'),
       ('HER2_luminal', 'HER2+\nluminal'), ('Luminal_B', 'Luminal B'), ('Luminal_A', 'Luminal A'), ('TNBC', 'TNBC')]
PROGRAMMES = [('HER2 amplicon', ['ERBB2', 'GRB7'], ['HER2_non_luminal', 'HER2_luminal'], 'HER2+'),
              ('Luminal', ['ESR1', 'PGR', 'FOXA1', 'GATA3'], ['Luminal_A', 'Luminal_B'], 'LumA, LumB'),
              ('Proliferation', ['MKI67', 'BIRC5', 'UBE2C'], ['Luminal_B', 'TNBC'], 'LumB, TNBC'),
              ('Basal', ['KRT5', 'KRT14', 'KRT17'], ['TNBC'], 'TNBC')]
SUB_COL = {'her2st_heldout': '#8C8C8C', 'HER2_non_luminal': '#D9608A', 'HER2_luminal': '#BE5CB0',
           'Luminal_B': '#9361C8', 'Luminal_A': '#6C68CC', 'TNBC': '#3E3A8C'}   # paper_theme subtype ramp
STRATA = ['HER2pos', 'LumB', 'LumA', 'Basal']
STRATUM_LAB = {'HER2pos': 'HER2+', 'LumB': 'Luminal B', 'LumA': 'Luminal A', 'Basal': 'Basal'}


def violin(v, n=200):
    from scipy.stats import gaussian_kde
    k = gaussian_kde(v); bw = k.factor * v.std(ddof=1)
    yy = np.linspace(v.min() - 3 * bw, v.max() + 3 * bw, n)
    return yy, k(yy)


def nature_theme():
    fs.apply()
    fs.INK, fs.REF, fs.REF_LW = 'black', '#8C8C8C', .5
    plt.rcParams.update({'text.color': 'black', 'axes.edgecolor': 'black', 'axes.labelcolor': 'black',
                         'xtick.color': 'black', 'ytick.color': 'black', 'axes.linewidth': .5,
                         'xtick.major.width': .5, 'ytick.major.width': .5, 'xtick.major.size': 2,
                         'ytick.major.size': 2, 'xtick.labelsize': fs.SMALL, 'ytick.labelsize': fs.SMALL,
                         'axes.labelsize': fs.LABEL, 'axes.labelpad': 1.5, 'xtick.major.pad': 1.5,
                         'ytick.major.pad': 1.5})


def draw():
    nature_theme()
    st = pd.read_csv(HERE / 'fig6_subtype.csv')
    tp = pd.read_csv(HERE / 'fig6_tcga_patient.csv')
    fig = fs.figure(180, 193)

    def title(x, y, l, s):
        fs.letter(fig, x, y, l)
        fs.text(fig, x + 5.2, y + .35, s, size=fs.TITLE, va='top', fontweight='bold')

    # ---- a: per-gene PCC by subtype, one small panel per predictor (v3), violins coloured by subtype
    title(1.5, 3, 'a', 'He et al.: accuracy by subtype')
    he = [('HER2_non_luminal', 'HER2+\nnon-lum'), ('HER2_luminal', 'HER2+\nlum'), ('Luminal_A', 'LumA'),
          ('Luminal_B', 'LumB'), ('TNBC', 'TNBC')]           # order and short labels as the earlier figure
    vals = {(p, s): st[(st.model == KEY[p]) & (st.subtype == s)].pcc.dropna().values for p in PRED for s, _ in he}
    tails = [violin(v)[0] for v in vals.values() if len(v) > 2]
    ylo, yhi = min(t.min() for t in tails), max(t.max() for t in tails)
    xs, w = fs.grid(16, 162, 3, 6)
    YA = (-.1, .45)
    for k, pname in enumerate(PRED):
        r, c = divmod(k, 3)
        ax = fs.axes(fig, xs[c], 12 + r * 27, w, 19)
        for j, (sub, _) in enumerate(he):
            v = vals[(pname, sub)]
            yy, dens = violin(v); half = .4 * dens / dens.max()
            keep = (yy >= YA[0]) & (yy <= YA[1])            # truncate in the data, so the pptx is cut too
            yy, half = yy[keep], half[keep]
            ax.fill_betweenx(yy, j - half, j + half, facecolor=fs.mix(SUB_COL[sub], 'white', .35),
                             edgecolor=fs.mix(SUB_COL[sub], 'black', .2), lw=.5, zorder=2)
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([j, j], [q1, q3], color='black', lw=1.0, solid_capstyle='butt', zorder=3)
            ax.plot([j - .14, j + .14], [med, med], color='white', lw=1.0, zorder=4)
        fs.ref_line(ax, y=0)
        ax.set_xlim(-.6, len(he) - .4); ax.set_ylim(*YA)          # v4: truncated (tails cut; see legend)
        ax.set_yticks([0, .2, .4], ['0', '0.2', '0.4'] if c == 0 else [])
        ax.set_xticks(range(len(he)), [lab for _, lab in he] if r == 2 else [])
        ax.tick_params(axis='x', length=0, labelsize=NAME_ROT)
        ax.set_title(pname, loc='left', fontsize=NAME_ROW, fontweight='bold', pad=2)
        if c == 0 and r == 1:
            ax.set_ylabel('PCC per gene')

    # ---- b: subtype markers, each in its own subtype(s)
    Y = 97
    title(1.5, Y, 'b', 'Subtype markers, in their own subtype')
    rows, groups = [], []
    for name, genes, subs, slab in PROGRAMMES:
        for g in genes:
            rows.append([st[(st.model == KEY[p]) & (st.subtype.isin(subs)) & (st.gene == g)].pcc.mean() for p in PRED])
        groups.append((name, slab, len(genes)))
    M = np.array(rows)
    ax = fs.axes(fig, 40, Y + 9, 56, 64)
    cm = LinearSegmentedColormap.from_list('dv', ['#9A9CAD', '#FFFFFF', '#8A86DA', INDIGO])
    lo, hi = -.15, .45
    for (i, j), v in np.ndenumerate(M):
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, ec='white', lw=.4,
                                   fc=cm((np.clip(v, lo, hi) - lo) / (hi - lo)) if np.isfinite(v) else '#EEEEEE'))
        if np.isfinite(v):
            ax.text(j, i, fs.fmt(0.0 if abs(v) < .005 else v, 2), ha='center', va='center', fontsize=5.0,
                    color='white' if v > .3 else 'black')
    genes_all = [g for _, gs, _, _ in PROGRAMMES for g in gs]
    ax.set_xlim(-.5, len(PRED) - .5); ax.set_ylim(len(genes_all) - .5, -.5)
    ax.set_yticks(range(len(genes_all)), genes_all); ax.tick_params(axis='y', length=0, labelsize=NAME_ROW)
    for t in ax.get_yticklabels():
        t.set_style('italic')
    fs.category_axis(ax, PRED); ax.tick_params(axis='x', length=0, labelsize=NAME_ROT)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    y0 = 0
    for name, slab, n in groups:                     # programme brackets on the left
        ax.plot([-3.55, -3.55], [y0 - .4, y0 + n - .6], color='black', lw=.5, clip_on=False)
        ax.text(-3.75, y0 + (n - 1) / 2, f'{name}\n({slab})', ha='right', va='center', fontsize=NOTE,
                linespacing=1.05)
        if y0:
            ax.axhline(y0 - .5, color='black', lw=.6)
        y0 += n
    fs.colour_bar(fig, 98, Y + 12, 18, cm, (lo, hi), [-.1, 0, .2, .4], w=1.2)
    fs.text(fig, 98.6, Y + 9.6, 'PCC', size=fs.TINY, ha='center', va='bottom')

    # ---- c: TCGA, per-patient r between predicted pseudo-bulk and bulk; the image-free average profile as a column
    title(110, Y, 'c', 'TCGA: pseudo-bulk vs bulk RNA-seq')
    ax = fs.axes(fig, 122, Y + 9, 56, 28)
    for j, c in enumerate(PRED):
        v = tp[tp.model == KEY[c]].r.values
        yy, dens = violin(v); half = .4 * dens / dens.max()
        ax.fill_betweenx(yy, j - half, j + half, facecolor=fs.mix(COL[c], 'white', .35),
                         edgecolor=fs.mix(COL[c], 'black', .2), lw=.5, zorder=2)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([j, j], [q1, q3], color='black', lw=1.0, solid_capstyle='butt', zorder=3)
        ax.plot([j - .14, j + .14], [med, med], color='white', lw=1.0, zorder=4)
    base = np.median(tp[tp.model == 'ridge_uni'].r_base)    # v5: image-free average profile as a bold line on top
    ax.plot([-.6, len(PRED) - .55], [base, base], color='black', lw=1.0, ls=(0, (4, 2)), zorder=5)
    ax.text(len(PRED) - .45, base, 'Average\nprofile', ha='left', va='center', fontsize=NOTE, linespacing=1.05)
    ax.set_ylim(.05, .7); ax.set_yticks([.2, .4, .6], ['0.2', '0.4', '0.6'])
    fs.category_axis(ax, PRED); ax.tick_params(axis='x', length=0, labelsize=NAME_ROT)
    ax.set_xlim(-.6, len(PRED) + 1.1)
    ax.set_ylabel('PCC with bulk RNA-seq')

    # ---- d: TCGA, share of patients whose pseudo-bulk beats the average profile
    title(110, Y + 49, 'd', 'TCGA: patients above the average profile')
    ax = fs.axes(fig, 122, Y + 58, 56, 22)
    for j, pname in enumerate(PRED):
        v = tp[tp.model == KEY[pname]].delta.values
        pct = 100 * (v > 0).mean()
        ax.bar(j, pct, width=.7, color=COL[pname], zorder=2)
        ax.text(j, pct + 2.5, f'{pct:.0f}', ha='center', va='bottom', fontsize=NOTE)
    fs.ref_line(ax, y=50)
    ax.set_ylim(0, 108); ax.set_yticks([0, 50, 100])
    fs.category_axis(ax, PRED); ax.tick_params(axis='x', length=0, labelsize=NAME_ROT)
    ax.set_ylabel('Patients (%)')
    return fig


def main():
    fig = draw()
    fs.save(fig, HERE / f'fig6_{V}')
    if '--pptx' in sys.argv:
        from mpl2pptx import save_pptx
        from paper_theme import apply_pptx_theme
        print('wrote', save_pptx(draw(), str(HERE / f'fig6_{V}.pptx'), theme=apply_pptx_theme))


if __name__ == '__main__':
    main()
