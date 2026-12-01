"""Fig 3 - The image encoder, not the architecture, sets accuracy; the test patient matters most.

Outputs fig3_v5.* (the version chosen for the paper: text +2 pt, as Fig 2 v9). History: v1 layout; v2 Fig 2 style
(bold x labels, encoders as a grey ramp, UNI as b's reference line); v3 white space removed; v4 text +2 pt;
v5 = v4 with the original marker sizes.

  a  each deep model vs ridge on its own frozen encoder (same scale): per-gene delta PCC, median and IQR;
     genes won and patients won at the right
  b  each encoder vs UNI, ridge on both, on that encoder's scale: per-gene delta PCC, median and IQR
  c  the encoder gap at every training size: ridge(encoder) - ridge(UNI) on the same training subsets, mean +/- SE
     over the 8 test patients
  d  every training-size fit, by test patient: ridge on CIGAR + context (TRIPLEX's own encoder and context);
     dots = training subsets, shade = number of training patients; TRIPLEX on top

Every comparison is within one target scale and one held-out patient. Per-gene PCC as in Fig 2.
Inputs: results_4_models/baseline_figs/{scripts/pcc_all.csv, encoder_sensitivity/pcc_encoders.csv},
        results_4_models/tsize_summary/{fit_scores.csv, paired_gap.csv}; alpha fixed to the k = 7 choice.
Run:  python3 fig3_v1.py [--pptx]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import figstyle as fs                                      # noqa: E402
from paper_theme import MODEL_COLORS                       # noqa: E402

V = 'v5'
R = Path('/Users/yifei/Documents/science/results_4_models')
B = R / 'baseline_figs'
T = R / 'tsize_summary'
ENC_COL = {'UNI': '#2B2D3A', 'CIGAR': '#4A4C5A', 'CTransPath': '#7A7C8C', 'ResNet-50': '#A2A4B2'}  # darker = stronger
ENC_MK = {'UNI': 'o', 'CIGAR': 'o', 'CTransPath': 's', 'ResNet-50': '^'}
ENC_MS = {'UNI': 3.4, 'CIGAR': 3.4, 'CTransPath': 3.1, 'ResNet-50': 3.6}
ENC_SCALE = {'CIGAR': 'cpm_panel_ln', 'CTransPath': 'mediannorm_panel_ln', 'ResNet-50': 'cp10k_full_log10'}
SCALE_LAB = {'cpm_panel_ln': 'ln CPM', 'mediannorm_panel_ln': 'median-norm', 'cp10k_full_log10': 'log CP10k, all',
             'cp10k_panel_log10': 'log CP10k'}
# deep model, its frozen encoder, ridge context
ARCH = [('TRIPLEX', 'CIGAR', 'local'), ('TRIPLEX', 'CIGAR', 'full'), ('Path2Space', 'CTransPath', 'local'),
        ('DeepPT', 'ResNet-50', 'local'), ('STFlow', 'UNI', 'local')]
TS_TAGS = {'CIGAR': ('ridge_cigar_local_cpm_panel_ln', 'ridge_uni_hest112_local_cpm_panel_ln'),
           'CTransPath': ('ridge_ctranspath_local_mediannorm_panel_ln', 'ridge_uni_hest112_local_mediannorm_panel_ln'),
           'ResNet-50': ('ridge_resnet50_local_cp10k_full_log10', 'ridge_uni_hest112_local_cp10k_full_log10')}
CIGF = 'ridge_cigar_full_cpm_panel_ln'
TRIPLEX = MODEL_COLORS['TRIPLEX']
KS = [1, 2, 4, 6, 7]
KCOL = dict(zip(KS, ['#DAD8F2', '#B1ADE6', '#8783D6', '#5752B5', '#24224F']))


BUMP = 2.0      # +2 pt on every text tier
fs.LETTER, fs.TITLE, fs.LABEL, fs.SMALL, fs.TINY = (v + BUMP for v in (fs.LETTER, fs.TITLE, fs.LABEL, fs.SMALL, fs.TINY))
fs.TIERS = (fs.LETTER, fs.TITLE, fs.LABEL, fs.SMALL, fs.TINY)


def nature_theme():
    fs.apply()
    fs.INK, fs.REF, fs.REF_LW = 'black', '#8C8C8C', .5
    plt.rcParams.update({'text.color': 'black', 'axes.edgecolor': 'black', 'axes.labelcolor': 'black',
                         'xtick.color': 'black', 'ytick.color': 'black', 'axes.linewidth': .5,
                         'xtick.major.width': .5, 'ytick.major.width': .5, 'xtick.major.size': 2,
                         'ytick.major.size': 2, 'xtick.labelsize': fs.SMALL, 'ytick.labelsize': fs.SMALL,
                         'axes.labelsize': fs.LABEL, 'axes.labelpad': 1.5, 'xtick.major.pad': 1.5,
                         'ytick.major.pad': 1.5})


# ---------------------------------------------------------------- data
def tables():
    a = pd.read_csv(B / 'scripts' / 'pcc_all.csv')
    e = pd.read_csv(B / 'encoder_sensitivity' / 'pcc_encoders.csv')
    model = a[a.comparator == 'Model'][['model', 'patient', 'gene', 'pcc']]
    ridge = e.rename(columns={'encoder': 'enc'})[['enc', 'context', 'scale', 'patient', 'gene', 'pcc']]
    # STFlow's UNI twin: the UNI ridge on STFlow's scale (log CP10k panel), stored with the Fig 2 tables
    st = a[(a.model == 'STFlow') & (a.comparator == 'Ridge local')][['patient', 'gene', 'pcc']]
    ridge = pd.concat([ridge, st.assign(enc='UNI', context='local', scale='cp10k_panel_log10')])
    return model, ridge


def ridge_of(ridge, enc, ctx, scale):
    return ridge[(ridge.enc == enc) & (ridge.context == ctx) & (ridge.scale == scale)][['patient', 'gene', 'pcc']]


def paired(x, y):
    """delta = y - x; per gene (mean over folds where both are defined) and per patient (mean over genes)"""
    d = x.merge(y, on=['patient', 'gene'], suffixes=('_x', '_y')).dropna()
    g = d.groupby('gene')[['pcc_x', 'pcc_y']].mean()
    g['delta'] = g.pcc_y - g.pcc_x
    p = d.groupby('patient')[['pcc_x', 'pcc_y']].mean()
    p['delta'] = p.pcc_y - p.pcc_x
    return g, p


def collect():
    model, ridge = tables()
    arch, enc = [], []
    for m, e, ctx in ARCH:
        sc = 'cp10k_panel_log10' if m == 'STFlow' else ENC_SCALE[e]
        g, p = paired(ridge_of(ridge, e, ctx, sc), model[model.model == m][['patient', 'gene', 'pcc']])
        arch.append(dict(model=m, encoder=e, context=ctx, scale=sc, g=g, p=p))
    for e in ['CIGAR', 'CTransPath', 'ResNet-50']:
        sc = ENC_SCALE[e]
        g, p = paired(ridge_of(ridge, 'UNI', 'local', sc), ridge_of(ridge, e, 'local', sc))   # delta = enc - UNI
        enc.append(dict(encoder=e, scale=sc, g=g, p=p))
    f = pd.read_csv(T / 'fit_scores.csv'); f = f[f.alpha_mode == 'k7']
    gap = []
    for e, (te, tu) in TS_TAGS.items():
        a_ = f[f.model == te][['test_patient', 'k', 'subset_id', 'pcc_mean']]
        u_ = f[f.model == tu][['test_patient', 'k', 'subset_id', 'pcc_mean']]
        d = a_.merge(u_, on=['test_patient', 'k', 'subset_id'], suffixes=('', '_uni'))
        d['gap'] = d.pcc_mean - d.pcc_mean_uni
        gap.append(d.groupby(['test_patient', 'k']).gap.mean().reset_index().assign(encoder=e))
    gap = pd.concat(gap)
    fits = f[f.model == CIGF][['test_patient', 'k', 'subset_id', 'train_patients', 'pcc_mean']]
    g2 = pd.read_csv(T / 'paired_gap.csv'); g2 = g2[g2.alpha_mode == 'k7']
    tri = g2[g2.ridge_model == CIGF].drop_duplicates('subset_id')[['test_patient', 'k', 'subset_id', 'triplex']]
    return arch, enc, gap, fits, tri


# ---------------------------------------------------------------- figure
def draw(arch, enc, gap, fits, tri):
    nature_theme()
    fig = fs.figure(180, 103)

    def title(x, y, l, s):
        fs.letter(fig, x, y, l)
        fs.text(fig, x + 5.2, y + .35, s, size=fs.TITLE, va='top', fontweight='bold')

    # ---- a: deep model vs ridge on its own encoder
    title(1.5, 3, 'a', 'Deep model vs ridge on its own encoder')
    AX, AW = 44, 30
    ax = fs.axes(fig, AX, 13.5, AW, 28)
    labs = []
    for j, it in enumerate(arch):
        d = it['g'].delta
        q1, med, q3 = np.percentile(d, [25, 50, 75])
        col = MODEL_COLORS[it['model']]
        ax.plot([q1, q3], [j, j], color=col, lw=1.0, solid_capstyle='butt')
        ax.plot(med, j, 'o', ms=2.8, mfc=col, mec='white', mew=.4, zorder=3)
        gw, pw = 100 * (d > 0).mean(), int((it['p'].delta > 0).sum())
        ax.text(1.06, j, f'{gw:.0f}%', transform=ax.get_yaxis_transform(), va='center', ha='left', fontsize=fs.TINY)
        ax.text(1.36, j, f'{pw}/8', transform=ax.get_yaxis_transform(), va='center', ha='left', fontsize=fs.TINY)
        enc_lab = it['encoder'] + (' + context' if it['context'] == 'full' else '')
        labs.append(f'{it["model"]}  ({enc_lab})')
    fs.ref_line(ax, x=0)
    ax.set_ylim(len(arch) - .5, -.5)
    ax.set_yticks(range(len(arch)), labs); ax.tick_params(axis='y', length=0, labelsize=fs.SMALL)
    ax.spines['left'].set_visible(False)
    ax.set_xlim(-.1, .05); ax.set_xticks([-.1, -.05, 0, .05], ['−0.10', '−0.05', '0', '0.05'])
    ax.set_xlabel('ΔPCC per gene, model − ridge', fontweight='bold')
    for x0, w0 in [(AX + AW * 1.06, 'Genes'), (AX + AW * 1.36, 'Patients')]:
        fs.text(fig, x0, 9.0, w0, size=fs.TINY, ha='left', va='bottom')
        fs.text(fig, x0, 11.9, 'won', size=fs.TINY, ha='left', va='bottom')

    # ---- b: encoder vs UNI, same scale
    title(97, 3, 'b', 'Encoder vs UNI, same scale')
    ax = fs.axes(fig, 116, 13.5, 38, 28)
    srt = sorted(enc, key=lambda it: -it['g'].delta.median())
    names = [it['encoder'] for it in srt]
    for i, it in enumerate(srt):
        q1, med, q3 = np.percentile(it['g'].delta, [25, 50, 75])
        ax.plot([q1, q3], [i, i], color=ENC_COL[it['encoder']], lw=1.0, solid_capstyle='butt')
        ax.plot(med, i, ENC_MK[it['encoder']], ms=ENC_MS[it['encoder']], mfc=ENC_COL[it['encoder']], mec='white',
                mew=.4, zorder=3)
        ax.text(1.04, i, SCALE_LAB[it['scale']], transform=ax.get_yaxis_transform(), va='center', ha='left',
                fontsize=fs.TINY, color='#6E7083')
    fs.ref_line(ax, x=0)
    ax.text(0, -.62, 'UNI', ha='center', va='bottom', fontsize=fs.TINY)
    ax.set_ylim(len(names) - .5, -.5)
    ax.set_yticks(range(len(names)), names); ax.tick_params(axis='y', length=0, labelsize=fs.SMALL)
    ax.spines['left'].set_visible(False)
    ax.set_xlim(-.05, .01); ax.set_xticks([-.04, -.02, 0], ['−0.04', '−0.02', '0'])
    ax.set_xlabel('ΔPCC per gene, encoder − UNI', fontweight='bold')
    fs.text(fig, 154 + 38 * .04, 11.9, 'Scale', size=fs.TINY, ha='left', va='bottom', color='#6E7083')

    # ---- c: encoder gap at every training size
    title(1.5, 53, 'c', 'Encoder gap at every training size')
    ax = fs.axes(fig, 19, 61, 46, 32)
    fs.ref_line(ax, y=0)
    for e in ['CIGAR', 'CTransPath', 'ResNet-50']:
        pt = gap[gap.encoder == e].pivot(index='test_patient', columns='k', values='gap')
        mu, se = pt.mean(), pt.std() / np.sqrt(len(pt))
        ax.fill_between(mu.index, mu - se, mu + se, color=ENC_COL[e], alpha=.10, lw=0)
        ax.plot(mu.index, mu.values, '-', marker=ENC_MK[e], ms=ENC_MS[e], lw=1.0, color=ENC_COL[e],
                mec='white', mew=.4)
        ax.text(7.35, mu[7], e, va='center', ha='left', fontsize=fs.TINY, color=ENC_COL[e])
    ax.set_xticks(KS); ax.set_xlim(.5, 11.6); ax.spines['bottom'].set_bounds(.5, 7.5)
    ax.set_ylim(-.034, .002); ax.set_yticks([-.03, -.02, -.01, 0], ['−0.03', '−0.02', '−0.01', '0'])
    ax.set_xlabel('Training patients (k)', fontweight='bold'); ax.set_ylabel('ΔPCC, encoder − UNI')

    # ---- d: every fit, by test patient
    title(77, 53, 'd', 'Every fit, by test patient')
    ax = fs.axes(fig, 91, 61, 86, 32)
    order = fits[fits.k == 7].groupby('test_patient').pcc_mean.mean().sort_values(ascending=False).index.tolist()
    off = {k: (i - 2) * .15 for i, k in enumerate(KS)}
    rng = np.random.default_rng(1)
    for i, P in enumerate(order):
        d = fits[fits.test_patient == P]
        if i % 2 == 0:
            ax.axvspan(i - .5, i + .5, color='#F4F4F7', lw=0, zorder=0)
        for k in KS:
            v = d[d.k == k].pcc_mean.values
            ax.scatter(i + off[k] + rng.uniform(-.04, .04, len(v)), v, s=2.2, color=KCOL[k], lw=0, zorder=2,
                       rasterized=True)
        m = d.groupby('k').pcc_mean.mean()
        ax.plot([i + off[k] for k in KS], m.values, color='black', lw=.6, zorder=3)
        t = tri[tri.test_patient == P].groupby('k').triplex.mean()
        ax.plot([i + off[k] + .045 for k in t.index], t.values, ls='none', marker='D', ms=2.6, mfc=TRIPLEX,
                mec='white', mew=.3, zorder=4)
    fs.ref_line(ax, y=0)
    ax.set_xlim(-.5, len(order) - .5); ax.set_xticks(range(len(order)), order); ax.tick_params(axis='x', length=0)
    ax.set_xlabel('Test patient', fontweight='bold'); ax.set_ylabel('Mean gene PCC')
    fs.key_row(fig, 92, 58.4, [(fs.glyph_marker(KCOL[k], hollow_=False, ms=2.2), f'k = {k}') for k in KS] +
               [(fs.glyph_marker(TRIPLEX, 'D', hollow_=False, ms=2.4), 'TRIPLEX')], size=fs.TINY, gap=1.4)
    return fig


def source_tables(arch, enc, gap, fits, tri):
    a = pd.concat([it['g'].assign(model=it['model'], encoder=it['encoder'], context=it['context'],
                                  scale=it['scale']).reset_index() for it in arch])
    a_p = pd.concat([it['p'].assign(model=it['model'], encoder=it['encoder'], context=it['context']).reset_index()
                     for it in arch])
    b = pd.concat([it['g'].rename(columns={'pcc_x': 'pcc_uni', 'pcc_y': 'pcc_encoder'})
                   .assign(encoder=it['encoder'], scale=it['scale']).reset_index() for it in enc])
    return {'a': a, 'a_patients': a_p, 'b': b, 'c': gap, 'd': fits, 'd_triplex': tri}


def main(pptx=False):
    arch, enc, gap, fits, tri = collect()
    fig = draw(arch, enc, gap, fits, tri)
    fs.save(fig, HERE / f'fig3_{V}')
    notes = {
        'a': 'Per gene: pcc_x = ridge on the model\'s own frozen encoder, pcc_y = deep model, same scale; delta = y - x. '
             'Gene value = mean over the 8 folds where both are defined.',
        'a_patients': 'Per held-out patient, gene-mean PCC of both; patients won = delta > 0.',
        'b': 'Per gene: ridge on UNI vs ridge on the encoder, on that encoder\'s scale; delta = encoder - UNI.',
        'c': 'Per test patient and k: mean over training subsets of ridge(encoder) - ridge(UNI), same subsets and scale. '
             'Figure: mean +/- SE over the 8 test patients.',
        'd': 'Ridge on CIGAR + context (ln CPM): every training subset; d_triplex: TRIPLEX on the same subsets.',
    }
    fs.write_source_data(source_tables(arch, enc, gap, fits, tri), HERE / f'fig3_{V}_source_data.xlsx', notes)
    for it in arch:
        print(f"{it['model']:10s} vs {it['encoder']:10s} {it['context']:5s} median {it['g'].delta.median():+.4f} "
              f"genes {100 * (it['g'].delta > 0).mean():.0f}% patients {(it['p'].delta > 0).sum()}/8")
    if pptx:
        from mpl2pptx import save_pptx
        from paper_theme import apply_pptx_theme
        fig = draw(arch, enc, gap, fits, tri)
        print('wrote', save_pptx(fig, str(HERE / f'fig3_{V}.pptx'), theme=apply_pptx_theme))


if __name__ == '__main__':
    main(pptx='--pptx' in sys.argv)
