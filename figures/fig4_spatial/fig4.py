"""New Fig 4 - Spatial structure sets predictability, for deep models and baselines alike.

Agreed figure order 2026-11-23 (see paper_figure_plan.md). Panels (v4, 2026-11-24: gene sets moved to the supplement, section-level baselines added):
  a  ERBB2 (strong spatial pattern) and DPM2 (none) in section E1, held-out patient E (the annotated section):
     measured, every deep model (sorted by PCC) and ridge on UNI; each map z-scored                (old Fig 4f)
  b  gene level: Moran's I vs PCC (mean of 8 models), 833 genes                         (old Fig 5a)
  c  section level: median Moran's I vs median PCC, n = 36                              (old Fig 5b)
  d  patient level: PCC per gene by held-out patient; median Moran's I vs median PCC    (old Fig 5c)
  e  the four baselines, gene level: Moran's I vs PCC per gene                          (old Fig 5d)
  f  the four baselines, section level: median Moran's I vs median PCC per section (ln CPM prediction files in
     results_4_models/ridge; region mean on the 8 annotated sections)
  gene_set_panel(): old Fig 4c, now drawn in ../supp_genesets/figS_genesets.py

Inputs: ../fig4/fig4_gene_sets.csv, fig4_maps_E1.csv (build_maps.py); ../fig5/{fig5_moran_section,fig5_pcc_section}.csv;
results_4_models/baseline_figs/scripts/{pcc_all,pcc_ann}.csv. Moran's I: log1p(panel CPM), 8-neighbour array
adjacency, row-standardised (fig5/build_fig5_data.py).
Run:  python3 fig4.py [--pptx]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import figstyle as fs                                      # noqa: E402
from paper_theme import MODEL_ORDER, INDIGO                # noqa: E402

V = 'v7'   # v7 (2026-11-30): no A/E/F grouping anywhere (one colour, no group lines or keys); v6 dropped the brackets
BUMP = 2.0
fs.LETTER, fs.TITLE, fs.LABEL, fs.SMALL, fs.TINY = (v + BUMP for v in (fs.LETTER, fs.TITLE, fs.LABEL, fs.SMALL, fs.TINY))
fs.TIERS = (fs.LETTER, fs.TITLE, fs.LABEL, fs.SMALL, fs.TINY)
NAME_ROW, NOTE = 6.5, 5.8

OLD4, OLD5 = HERE.parent / 'fig4', HERE.parent / 'fig5'
R = Path('/Users/yifei/Documents/science/results_4_models')
SETS = [('all', 'All genes'), ('hvg', 'HVGs'), ('svg', 'SVGs'), ('marker', 'Markers')]
SET_COL = {'all': '#C4C5CF', 'hvg': '#9C98DE', 'svg': '#5752B5', 'marker': '#24224F'}
MAP_CMAP = {'ERBB2': 'Purples', 'DPM2': 'RdPu'}
LOW = ['A', 'E', 'F']
REST_COL, LOW_COL = INDIGO, '#DE5A44'
BASE4 = {'Train mean': '#C4C5CF', 'Region mean': '#A2A4B2', 'Ridge (local)': '#7A7C8C', 'Ridge (context)': '#4A4C5A'}


def nature_theme():
    fs.apply()
    fs.INK, fs.REF, fs.REF_LW = 'black', '#8C8C8C', .5
    plt.rcParams.update({'text.color': 'black', 'axes.edgecolor': 'black', 'axes.labelcolor': 'black',
                         'xtick.color': 'black', 'ytick.color': 'black', 'axes.linewidth': .5,
                         'xtick.major.width': .5, 'ytick.major.width': .5, 'xtick.major.size': 2,
                         'ytick.major.size': 2, 'xtick.labelsize': fs.SMALL, 'ytick.labelsize': fs.SMALL,
                         'axes.labelsize': fs.LABEL, 'axes.labelpad': 1.5, 'xtick.major.pad': 1.5,
                         'ytick.major.pad': 1.5})


def violin(v, n=200):
    from scipy.stats import gaussian_kde
    k = gaussian_kde(v); bw = k.factor * v.std(ddof=1)
    yy = np.linspace(v.min() - 3 * bw, v.max() + 3 * bw, n)
    return yy, k(yy)


def stars(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else ''


def p_stars(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else 'ns'


def rho_txt(x, y):
    r, p = spearmanr(x, y)
    return f'Spearman ρ = {fs.fmt(r, 2)} {p_stars(p)}'


def binned(ax, x, y, col, nb=10):
    q = pd.qcut(x, nb, labels=False, duplicates='drop')
    d = pd.DataFrame({'x': x, 'y': y, 'q': q}).groupby('q').median()
    ax.plot(d.x, d.y, color=col, lw=1.1, marker='o', ms=2.2, mfc='white', mec=col, mew=.6, zorder=4)


def gene_set_panel(fig, gs, Y, head):
    """Per-gene PCC by gene set, one small panel per model (old Fig 4c). head(y) draws the panel title."""
    head(Y)
    fs.key_row(fig, 52, Y + 1.9, [(fs.glyph_box(SET_COL[k]), lab) for k, lab in SETS], size=fs.TINY, gap=1.6)
    xs, w = fs.grid(15, 163, 8, 2.6)
    tails = [violin(gs[(gs.model == m) & (gs[k] == True)].pcc.dropna().values)[0] for m in MODEL_ORDER
             for k, _ in SETS[:3]]
    YLO = min(t.min() for t in tails) - .02
    BR0, BRSTEP = max(t.max() for t in tails) + .03, .13
    YTOP = BR0 + 3 * BRSTEP + .02
    for i, m in enumerate(MODEL_ORDER):
        ax = fs.axes(fig, xs[i], Y + 11, w, 25)
        d = gs[gs.model == m]
        allv = d[d['all'] == True].pcc.dropna().values
        nb = 0
        for j, (k, lab) in enumerate(SETS):
            v = d[d[k] == True].pcc.dropna().values
            if k == 'marker':
                ax.bar(j, v.mean(), width=.6, color=fs.mix(SET_COL[k], 'white', .55), lw=0, zorder=2)
                ax.plot([j - .3, j + .3], [np.median(v)] * 2, color=SET_COL[k], lw=1.2, zorder=4)
                ax.scatter(np.full(len(v), j) + np.linspace(-.14, .14, len(v)), v, s=4, color=SET_COL[k], lw=0,
                           zorder=3)
            else:
                yy, dens = violin(v)
                half = .4 * dens / dens.max()
                ax.fill_betweenx(yy, j - half, j + half, facecolor=fs.mix(SET_COL[k], 'white', .25),
                                 edgecolor=fs.mix(SET_COL[k], 'black', .25), lw=.5, zorder=2)
                q1, med, q3 = np.percentile(v, [25, 50, 75])
                ax.plot([j, j], [q1, q3], color='black', lw=1.0, solid_capstyle='butt', zorder=3)
                ax.plot([j - .14, j + .14], [med, med], color='white', lw=1.0, zorder=4)
            if k != 'all':   # vs the panel genes outside the set (disjoint complement); exploratory, uncorrected
                comp = d[(d['all'] == True) & (d[k] != True)].pcc.dropna().values
                s = stars(mannwhitneyu(v, comp, alternative='two-sided').pvalue)
                if s:
                    yb = BR0 + nb * BRSTEP
                    ax.plot([0, 0, j, j], [yb - .018, yb, yb, yb - .018], color='black', lw=.5, zorder=5)
                    ax.text(j / 2, yb - .012, s, ha='center', va='bottom', fontsize=6.5)
                    nb += 1
        fs.ref_line(ax, y=0)
        ax.set_xlim(-.6, 3.6); ax.set_xticks([])
        ax.spines['bottom'].set_visible(False)
        ax.set_ylim(YLO, YTOP); ax.set_yticks([0, .3, .6], ['0', '0.3', '0.6'] if i == 0 else [])
        ax.set_title(m, fontsize=NAME_ROW, pad=8)
        if i == 0:
            ax.set_ylabel('PCC per gene')


# ---- ground truth for panel a (section E1): 'he' = the pathologist's annotated H&E, 'labels' = the same labels on
# the spot grid (the labels the region mean uses). Alignment: spot array (x, y) -> H&E pixels is axis-aligned
# (ST-spotfiles/E1_selection.tsv: px = 291.32 x - 314.2, py = 291.11 y - 285.2, rmse ~ 11 px), and the annotated PNG
# is the H&E downscaled by 1.6108; checked by overlaying the label file on the PNG.
GT = None
HER2ST = Path('/Users/yifei/Documents/science/her2st/data')
GT_COL = {'invasive cancer': '#E3262B', 'immune infiltrate': '#E8C400', 'connective tissue': '#3D4FC4'}
UNDET = '#D9D9DE'
GT_SHORT = {'invasive cancer': 'Tumour', 'immune infiltrate': 'Immune', 'connective tissue': 'Connective'}
_K, _AX, _BX, _AY, _BY = 1.6108, 291.32, -314.2, 291.11, -285.2


def ground_truth(fig, x, y0, w, spots):
    ax = fs.axes(fig, x, y0 + 4, w, w)
    if GT == 'he':
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        im = Image.open(HER2ST / 'ST-pat/img/E1_annotated.png').convert('RGB')
        W, H = im.size
        im.thumbnail((700, 700))
        ext = ((0 - _BX) / _AX, (W * _K - _BX) / _AX, (H * _K - _BY) / _AY, (0 - _BY) / _AY)
        ax.imshow(np.asarray(im), extent=ext, interpolation='lanczos')
    else:
        lab = pd.read_csv(HER2ST / 'ST-pat/lbl/E1_labeled_coordinates.tsv', sep='\t').dropna(subset=['x', 'y', 'label'])
        lab = {f'{int(round(a))}x{int(round(b))}': str(l) for a, b, l in zip(lab.x, lab.y, lab.label)}
        c = [GT_COL.get(lab.get(f'{gx}x{gy}', 'undetermined'), UNDET) for gx, gy in zip(spots.gx, spots.gy)]
        ax.scatter(spots.gx, spots.gy, c=c, s=1.6, lw=0)
    ax.set_xlim(1, 33); ax.set_ylim(34, 2); ax.set_aspect('equal'); ax.axis('off')
    fs.text(fig, x + w / 2, y0 + .2, 'Pathologist', size=NOTE, ha='center', va='top')
    fs.text(fig, x + w / 2, y0 + 2.5, 'annotation', size=NOTE, ha='center', va='top')


def draw():
    nature_theme()
    gs = pd.read_csv(OLD4 / 'fig4_gene_sets.csv')
    maps = pd.read_csv(HERE / 'fig4_maps_E1.csv')
    msec = pd.read_csv(OLD5 / 'fig5_moran_section.csv')
    psec = pd.read_csv(OLD5 / 'fig5_pcc_section.csv')
    a_all = pd.read_csv(R / 'baseline_figs/scripts/pcc_all.csv')
    a_ann = pd.read_csv(R / 'baseline_figs/scripts/pcc_ann.csv')
    mod = a_all[a_all.comparator == 'Model']
    gm = msec.groupby('gene').moran.mean()
    fig = fs.figure(180, 243)

    def title(x, y, l, s):
        fs.letter(fig, x, y, l)
        fs.text(fig, x + 5.2, y + .35, s, size=fs.TITLE, va='top', fontweight='bold')

    # ---- a: maps, the original old Fig 4f grid (measured, every model by PCC, ridge on UNI)
    title(1.5, 3, 'a', 'ERBB2 and DPM2 in section E1 (held-out patient E)')
    xs, w = fs.grid(13, 153, 11 if GT else 10, 1.2 if GT else 1.4)
    off = 1 if GT else 0                                 # column 0 holds the ground truth (ERBB2 row) and its key
    for row, gene in enumerate(['ERBB2', 'DPM2']):
        d = maps[maps.gene == gene]
        r = d.groupby('model').apply(lambda q: np.corrcoef(q.truth, q.pred)[0, 1])
        order = ['Measured'] + r.drop('Ridge (UNI)').sort_values(ascending=False).index.tolist() + ['Ridge (UNI)']
        y0 = 7 + row * 21
        fs.text(fig, 5.5, y0 + 9.5, gene, size=fs.SMALL, rotation=90, ha='center', va='center', style='italic',
                fontweight='bold')
        if GT and row == 0:
            ground_truth(fig, xs[0], y0, w, d[d.model == 'Path2Space'])
        if GT and row == 1:
            for k, (lab, c) in enumerate(GT_COL.items()):      # short names fit the column; legend gives the full ones
                fs.key_row(fig, xs[0], y0 + 7 + k * 3.0, [(fs.glyph_box(c), GT_SHORT[lab])], size=NOTE, gap=.8)
        for i, mname in enumerate(order):
            i += off
            ax = fs.axes(fig, xs[i], y0 + 4, w, w)
            q = d[d.model == ('Path2Space' if mname == 'Measured' else mname)]
            v = q.truth if mname == 'Measured' else q.pred
            z = (v - v.mean()) / v.std()
            ax.scatter(q.gx, q.gy, c=np.clip(z, -2, 2.5), cmap=MAP_CMAP[gene], vmin=-2, vmax=2.5, s=1.6, lw=0)
            ax.set_xlim(1, 33); ax.set_ylim(34, 2); ax.set_aspect('equal'); ax.axis('off')
            fs.text(fig, xs[i] + w / 2, y0 + .2, mname, size=NOTE, ha='center', va='top')
            if mname != 'Measured':
                pv = 0.0 if abs(r[mname]) < .005 else r[mname]
                fs.text(fig, xs[i] + w / 2, y0 + 2.5, f'PCC {fs.fmt(pv, 2)}', size=NOTE, ha='center', va='top',
                        color='#4A4C5A')
        fs.colour_bar(fig, 168.5, y0 + 6, 10, plt.get_cmap(MAP_CMAP[gene]), (-2, 2.5), [-2, 2.5],
                      labels=['low', 'high'], w=1.2)

    # ---- b: gene level
    Yc = 51
    title(1.5, Yc, 'b', 'Genes')
    ax = fs.axes(fig, 16, Yc + 9, 40, 32)
    gp = mod.groupby(['gene', 'model']).pcc.mean().groupby('gene').mean()
    j = pd.concat([gm, gp], axis=1, join='inner').dropna()
    ax.scatter(j.moran, j.pcc, s=1.6, color=REST_COL, alpha=.45, lw=0, rasterized=True)
    binned(ax, j.moran.values, j.pcc.values, 'black')
    fs.ref_line(ax, y=0)
    ax.set_xlabel("Moran's I", fontweight='bold'); ax.set_ylabel('PCC (mean of 8 models)')
    ax.text(.03, .97, rho_txt(j.moran, j.pcc), transform=ax.transAxes, va='top', fontsize=NOTE)
    ax.text(.03, .88, f'n = {len(j)} genes', transform=ax.transAxes, va='top', fontsize=NOTE, color='#6E7083')

    # ---- c: section level
    title(62, Yc, 'c', 'Sections')
    ax = fs.axes(fig, 76, Yc + 9, 40, 32)
    sm = msec.groupby('section').moran.median()
    sp = psec[psec.model.isin(MODEL_ORDER)].groupby(['section', 'gene']).pcc.mean().groupby('section').median()
    s = pd.concat([sm, sp], axis=1, join='inner')
    ax.scatter(s.moran, s.pcc, s=9, color=REST_COL, lw=0)
    ax.set_xlabel("Median Moran's I", fontweight='bold'); ax.set_ylabel('Median PCC')
    ax.text(.03, .97, rho_txt(s.moran, s.pcc), transform=ax.transAxes, va='top', fontsize=NOTE)
    ax.text(.03, .88, f'n = {len(s)} sections', transform=ax.transAxes, va='top', fontsize=NOTE, color='#6E7083')

    # ---- e: patient level
    Ye = Yc + 51
    title(1.5, Ye, 'd', 'Patients')
    pg = mod.groupby(['patient', 'gene']).pcc.mean().dropna().reset_index()
    order = pg.groupby('patient').pcc.median().sort_values(ascending=False).index.tolist()
    wide = pg.pivot(index='gene', columns='patient', values='pcc').dropna()
    ax = fs.axes(fig, 16, Ye + 11, 78, 28)
    for i, P in enumerate(order):
        v = pg[pg.patient == P].pcc.values
        col = REST_COL
        yy, dens = violin(v); half = .4 * dens / dens.max()
        ax.fill_betweenx(yy, i - half, i + half, facecolor=fs.mix(col, 'white', .55),
                         edgecolor=fs.mix(col, 'black', .2), lw=.5, zorder=2)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([i, i], [q1, q3], color='black', lw=1.0, solid_capstyle='butt', zorder=3)
        ax.plot([i - .14, i + .14], [med, med], color='white', lw=1.0, zorder=4)
    top = max(violin(pg[pg.patient == P].pcc.values)[0].max() for P in order)
    ax.set_ylim(None, top + .05)
    fs.ref_line(ax, y=0)
    ax.set_xlim(-.6, len(order) - .4); ax.set_xticks(range(len(order)), order); ax.tick_params(axis='x', length=0)
    ax.set_xlabel('Held-out patient', fontweight='bold'); ax.set_ylabel('PCC per gene')

    ax2 = fs.axes(fig, 112, Ye + 11, 34, 28)
    mor = msec.groupby(['patient', 'gene']).moran.mean().unstack(0).dropna()
    pm = mor.median(); pp = pg.groupby('patient').pcc.median()
    for P in pp.index:
        col = REST_COL
        ax2.scatter(pm[P], pp[P], s=14, color=col, lw=0, zorder=3)
        dx, dy, ha = {'G': (-.004, .004, 'right'), 'H': (.004, -.009, 'left'), 'F': (-.003, .004, 'right')}.get(
            P, (.004, .003, 'left'))
        ax2.text(pm[P] + dx, pp[P] + dy, P, fontsize=NOTE, color=col, ha=ha)
    ytop = pp.max() * 1.12; xrt = pm.max() * 1.12
    ax2.set_xlim(0, xrt); ax2.set_ylim(0, ytop)
    ax2.set_xticks([.05, .1, .15], ['0.05', '0.10', '0.15'])
    ax2.set_xlabel("Median Moran's I", fontweight='bold'); ax2.set_ylabel('Median PCC')
    ax2.text(.97, .05, rho_txt(pm.loc[pp.index], pp), transform=ax2.transAxes, ha='right', fontsize=NOTE)

    # ---- f: baselines
    Yf = Ye + 50
    title(1.5, Yf, 'e', "Baselines, genes: low Moran's I, low PCC")
    tm = a_all[(a_all.comparator == 'Model') & (a_all.model == 'TRIPLEX')].assign(pcc=0.0)
    base = [('Train mean', tm),
            ('Region mean', a_ann[(a_ann.comparator == 'Region mean') & (a_ann.model == 'TRIPLEX')]),
            ('Ridge (local)', a_all[(a_all.comparator == 'Ridge local') & (a_all.model == 'TRIPLEX')]),
            ('Ridge (context)', a_all[(a_all.comparator == 'Ridge + context') & (a_all.model == 'TRIPLEX')])]
    xs, w = fs.grid(16, 162, 4, 7)
    for i, (name, d) in enumerate(base):
        col = BASE4[name]
        ax = fs.axes(fig, xs[i], Yf + 9, w, 26)
        g = d.groupby('gene').pcc.mean()
        jj = pd.concat([gm, g], axis=1, join='inner').dropna()
        ax.scatter(jj.moran, jj.pcc, s=1.6, color=fs.mix(col, 'white', .15), alpha=.5, lw=0, rasterized=True)
        binned(ax, jj.moran.values, jj.pcc.values, 'black')
        fs.ref_line(ax, y=0)
        ax.set_ylim(-.1, .45); ax.set_yticks([0, .2, .4], ['0', '0.2', '0.4'] if i == 0 else [])
        ax.set_xlim(-.02, .3); ax.set_xticks([0, .1, .2, .3], ['0', '0.1', '0.2', '0.3'])
        ax.set_title(name, fontsize=NAME_ROW, pad=3)
        if name == 'Train mean':
            ax.text(.97, .9, 'constant prediction:\nPCC = 0 for every gene', transform=ax.transAxes, ha='right',
                    va='top', fontsize=NOTE, color='#6E7083', linespacing=1.1)
        else:
            ax.text(.03, .97, rho_txt(jj.moran, jj.pcc), transform=ax.transAxes, va='top', fontsize=NOTE)
        if i == 0:
            ax.set_ylabel('PCC per gene')
    fs.text(fig, (xs[0] + xs[-1] + w) / 2, Yf + 9 + 26 + 6, "Moran's I", size=fs.LABEL, ha='center', va='top',
            fontweight='bold')

    # ---- f: baselines, section level (as c, for each baseline; sections_baselines.py drew it first)
    Yg = Yf + 45
    title(1.5, Yg, 'f', 'Baselines, sections')
    sb = baseline_sections(msec)
    for i, (name, _) in enumerate(BASE_RUNS):
        d = sb[sb.baseline == name]
        ax = fs.axes(fig, xs[i], Yg + 9, w, 26)
        ax.scatter(d.moran, d.pcc, s=7, color=REST_COL, lw=0)
        fs.ref_line(ax, y=0)
        ax.set_xlim(0, .25); ax.set_xticks([0, .1, .2], ['0', '0.1', '0.2'])
        ax.set_ylim(-.03, .45); ax.set_yticks([0, .2, .4], ['0', '0.2', '0.4'] if i == 0 else [])
        ax.set_title(name, fontsize=NAME_ROW, pad=3)
        if name == 'Train mean':
            ax.text(.97, .9, 'constant prediction:\nPCC = 0 for every gene', transform=ax.transAxes, ha='right',
                    va='top', fontsize=NOTE, color='#6E7083', linespacing=1.1)
        else:
            ax.text(.03, .97, rho_txt(d.moran, d.pcc), transform=ax.transAxes, va='top', fontsize=NOTE)
            ax.text(.03, .86, f'n = {len(d)} sections', transform=ax.transAxes, va='top', fontsize=NOTE,
                    color='#6E7083')
        if i == 0:
            ax.set_ylabel('Median PCC')
    fs.text(fig, (xs[0] + xs[-1] + w) / 2, Yg + 9 + 26 + 6, "Median Moran's I", size=fs.LABEL, ha='center',
            va='top', fontweight='bold')
    return fig


# section-level baselines: per-gene PCC within each section from the ln CPM prediction files, median over genes
RID = R / 'ridge'
BASE_RUNS = [('Train mean', 'train_mean_cpm_panel_ln'), ('Region mean', 'region_mean_cpm_panel_ln'),
             ('Ridge (local)', 'ridge_uni_hest112_local_cpm_panel_ln'),
             ('Ridge (context)', 'ridge_uni_hest112_ring1_cpm_panel_ln')]


def gene_pcc(truth, pred):
    t = truth - truth.mean(0); p = pred - pred.mean(0)
    den = np.sqrt((t ** 2).sum(0) * (p ** 2).sum(0))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (t * p).sum(0) / den, np.nan)


def baseline_sections(msec):
    rows = []
    for name, run in BASE_RUNS:
        for f in sorted((RID / run).glob('fold_*/preds/*.npz')):
            z = np.load(f, allow_pickle=True)
            r = (np.zeros(z['truth'].shape[1]) if name == 'Train mean'        # constant prediction: PCC := 0
                 else gene_pcc(z['truth'].astype(float), z['pred'].astype(float)))
            rows.append(dict(baseline=name, section=f.stem, patient=f.stem[0], pcc=float(np.nanmedian(r))))
    return pd.DataFrame(rows).join(msec.groupby('section').moran.median(), on='section')


def main():
    """python3 fig4.py [--gt he|labels] [--pptx]; without --gt, panel a has no ground-truth column."""
    global GT
    GT = sys.argv[sys.argv.index('--gt') + 1] if '--gt' in sys.argv else None
    stem = f'fig4_{V}' + (f'_{GT}' if GT else '')
    fs.save(draw(), HERE / stem)
    if '--pptx' in sys.argv:
        from mpl2pptx import save_pptx
        from paper_theme import apply_pptx_theme
        print('wrote', save_pptx(draw(), str(HERE / f'{stem}.pptx'), theme=apply_pptx_theme))


if __name__ == '__main__':
    main()
