"""Measurement-noise ceiling for HER2ST, and the Moran's I - accuracy association controlled for it.

Split-half reliability by binomial thinning: each spot's counts c are split into c1 ~ Binomial(c, 1/2) and
c2 = c - c1, which are independent given the spot's true expression under Poisson sampling. Both halves are put on
an expression scale with their own depth (make_target in st_benching/ridge/data.py), and per gene
    r_half = PCC(x1, x2)                       computed like the headline: spots of a held-out patient pooled
    rel    = 2 r_half / (1 + r_half)           Spearman-Brown: reliability of full-depth data (0 if r_half <= 0)
    ceil   = sqrt(rel)                         PCC a perfect predictor of the true signal reaches against the data
Averaged over 5 thinning seeds. Thinning removes Poisson sampling noise only, so ceil is an upper bound.

Levels
  (1) per gene x held-out patient, on each of scales 1-5      -> ceiling_gene_patient.csv
  (2) within invasive cancer (annotated sections), genes and programme scores (mean z over a group's genes),
      with the PCC that models and ridge reach for the same programme scores   -> ceiling_tumour.csv
  (3) per model: PCC as a fraction of the ceiling on its own scale           -> npcc_model.csv
  (4) gene level: Moran's I vs PCC, controlled for expression, detection and reliability -> moran_controls.csv
  (5) per patient summary                                                    -> ceiling_patient.csv
Outputs in results_4_models/noise/.  Run:  python3 supplementary_src/noise_ceiling.py
"""
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

warnings.filterwarnings('ignore')
os.environ.setdefault('STNET_DENOM', '/Users/yifei/Documents/science/st_benching/panels/stnet_denominator.csv')
HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'supplementary')  # LaTeX tables for Overleaf
sys.path.insert(0, HERE)
from ann_loaders import ANN, ANN_SRC, LBL, MODELS, PAT, R, SCALE, SCALE_NO, SCI, ridge_ann  # noqa: E402
from ridge import data  # noqa: E402
from ridge.solver import gene_pcc  # noqa: E402

OUT = f'{R}/noise'
os.makedirs(OUT, exist_ok=True)
ROOT = f'{SCI}/her2st/data'
GENES = data.load_panel(f'{SCI}/st_benching/panels/panel_833.txt')
SCALES = list(SCALE_NO)
SEEDS = range(5)
MIN_REL = 0.1
GROUPS = {
    'Immune/stromal': ['ALLOGRAFT_REJECTION', 'INTERFERON_GAMMA_RESPONSE', 'INTERFERON_ALPHA_RESPONSE',
                       'INFLAMMATORY_RESPONSE', 'IL6_JAK_STAT3_SIGNALING', 'COMPLEMENT',
                       'EPITHELIAL_MESENCHYMAL_TRANSITION', 'ANGIOGENESIS', 'COAGULATION'],
    'Growth/metabolism': ['MYC_TARGETS_V1', 'MTORC1_SIGNALING', 'CHOLESTEROL_HOMEOSTASIS'],
    'Proliferation': ['E2F_TARGETS', 'G2M_CHECKPOINT'],
}
mp = pd.read_csv(f'{HERE}/hallmark_panel_map.csv')
GSETS = {k: sorted(set(mp[mp.gs_name.isin('HALLMARK_' + s for s in v)].gene) & set(GENES)) for k, v in GROUPS.items()}
GIDX = {k: np.array([GENES.index(g) for g in v]) for k, v in GSETS.items()}


def spearman_brown(r):
    r = np.asarray(r, float)
    return np.where(r > 0, 2 * r / (1 + r), 0.0)


# ---------------- counts of the scored spots (the ridge run's spots), per patient
REF = f'{R}/ridge/ridge_uni_hest112_local_cpm_panel_ln'


def patient_counts(P):
    C, lf, secs, sids = [], [], [], []
    for f in sorted(glob.glob(f'{REF}/fold_{P}/preds/{P}*.npz')):
        sec = os.path.basename(f)[:-4]
        sid = [data.norm_spot_id(s) for s in np.load(f, allow_pickle=True)['spot_id']]
        df = data.read_counts_df(sec, ROOT).loc[sid]
        lf.append(df.sum(1).to_numpy(float))
        C.append(df.reindex(columns=GENES, fill_value=0).to_numpy(float))
        secs += [sec] * len(sid); sids += sid
    return np.vstack(C), np.concatenate(lf), np.array(secs), np.array(sids)


COUNTS = {P: patient_counts(P) for P in PAT}
# sanity: scale 1 of the full counts reproduces the ridge run's stored truth
_C, _lf, _s, _id = COUNTS['A']
_t = np.vstack([np.load(f, allow_pickle=True)['truth'] for f in sorted(glob.glob(f'{REF}/fold_A/preds/A*.npz'))])
print('scale-1 truth check, max |diff|:', float(np.abs(data.make_target('cpm_panel_ln', _C, _lf, _s) - _t).max()))


def halves(P, seed):
    C, lf, secs, sids = COUNTS[P]
    rng = np.random.default_rng(1000 * seed + PAT.index(P))
    c1 = rng.binomial(C.astype(np.int64), 0.5).astype(float); c2 = C - c1
    rest = np.clip(np.round(lf - C.sum(1)), 0, None).astype(np.int64)
    r1 = rng.binomial(rest, 0.5)
    return (c1, c1.sum(1) + r1), (c2, c2.sum(1) + (rest - r1))


STNET_D = {}


def target(scale, c, lf, P):
    C, lf_full, secs, sids = COUNTS[P]
    keys = [f'{s}:{i}' for s, i in zip(secs, sids)]
    if scale == 'stnet_lognorm':
        # ST-Net divides by a per-spot total over its own gene list. For a half, thin that total with the half's
        # share of the full depth, so the two halves do not share an identical per-spot offset.
        if P not in STNET_D:
            STNET_D[P] = data.load_stnet_denominator(keys)
        d = STNET_D[P] * np.divide(lf, lf_full, out=np.full(len(lf), 0.5), where=lf_full > 0)
        return np.log1p(c) - np.log(np.clip(d, 1e-9, None))[:, None]
    return data.make_target(scale, c, lf, secs, keys=keys).astype(float)


def prog_score(X, idx):
    """per spot: mean over the group's genes of the gene's z-score across the given spots."""
    Z = X[:, idx]
    sd = Z.std(0)
    ok = sd > 0
    return ((Z[:, ok] - Z[:, ok].mean(0)) / sd[ok]).mean(1)


def pcc1(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


# ---------------- (1) gene x patient ceilings, and (2) within-tumour reliability, on every scale
rows, trows = [], []
for scale in SCALES:
    for P in PAT:
        C, lf, secs, sids = COUNTS[P]
        lab = np.array([LBL[P].get(s) if sec == ANN[P] else None for sec, s in zip(secs, sids)], dtype=object)
        inv = lab == 'invasive cancer'
        rh, rt, rp = [], [], {k: [] for k in GSETS}
        for seed in SEEDS:
            (c1, l1), (c2, l2) = halves(P, seed)
            x1, x2 = target(scale, c1, l1, P), target(scale, c2, l2, P)
            rh.append(gene_pcc(x1, x2))
            rt.append(gene_pcc(x1[inv], x2[inv]))
            for k, idx in GIDX.items():
                rp[k].append(pcc1(prog_score(x1[inv], idx), prog_score(x2[inv], idx)))
        rh, rt = np.nanmean(rh, 0), np.nanmean(rt, 0)
        x = target(scale, C, lf, P)
        rows.append(pd.DataFrame(dict(scale=scale, patient=P, gene=GENES, r_half=rh, rel=spearman_brown(rh),
                                      mean_x=x.mean(0), detect=(C > 0).mean(0), n_spots=len(C))))
        trows.append(pd.DataFrame(dict(scale=scale, patient=P, level='gene', unit=GENES, r_half=rt,
                                       rel=spearman_brown(rt), n_spots=int(inv.sum()))))
        trows.append(pd.DataFrame(dict(scale=scale, patient=P, level='programme', unit=list(rp),
                                       r_half=[np.nanmean(v) for v in rp.values()],
                                       rel=spearman_brown([np.nanmean(v) for v in rp.values()]),
                                       n_spots=int(inv.sum()))))
CEIL = pd.concat(rows); CEIL['ceil'] = np.sqrt(CEIL.rel)
CEIL.to_csv(f'{OUT}/ceiling_gene_patient.csv', index=False, float_format='%.5f')
TUM = pd.concat(trows); TUM['ceil'] = np.sqrt(TUM.rel)

# programme-score PCC within invasive cancer: models (own scale) and ridge (same scale)


def prog_pcc(A):
    out = {k: [] for k in GSETS}
    for P in PAT:
        pred, truth, sid, genes = A[P]
        assert list(genes) == GENES, 'gene order'
        m = np.array([LBL[P].get(s) for s in sid], dtype=object) == 'invasive cancer'
        for k, idx in GIDX.items():
            out[k].append(pcc1(prog_score(pred[m], idx), prog_score(truth[m], idx)))
    return {k: np.nanmean(v) for k, v in out.items()}


prow = []
for m in MODELS:
    pm = prog_pcc(ANN_SRC[m]())
    pr = prog_pcc(ridge_ann(f'ridge_uni_hest112_local_{SCALE[m]}'))
    for k in GSETS:
        prow.append(dict(model=m, scale=SCALE[m], programme=k, model_pcc=pm[k], ridge_pcc=pr[k]))
PROG = pd.DataFrame(prow)
tp = TUM[TUM.level == 'programme'].groupby(['scale', 'unit'])[['r_half', 'rel']].mean().reset_index()
tp['ceil'] = np.sqrt(tp.rel)
PROG = PROG.merge(tp.rename(columns={'unit': 'programme'}), on=['scale', 'programme'])
TUM.to_csv(f'{OUT}/ceiling_tumour.csv', index=False, float_format='%.5f')
PROG.to_csv(f'{OUT}/programme_tumour.csv', index=False, float_format='%.5f')

# ---------------- (3) model and ridge PCC as a fraction of the ceiling on their own scale
pa = pd.read_csv(f'{R}/baseline_figs/scripts/pcc_all.csv')
nrow = []
for m in MODELS:
    c = CEIL[CEIL.scale == SCALE[m]][['patient', 'gene', 'rel', 'ceil']]
    for comp in ('Model', 'Ridge local'):
        d = pa[(pa.model == m) & (pa.comparator == comp)][['patient', 'gene', 'pcc']].merge(c, on=['patient', 'gene'])
        g = d.dropna().groupby('gene')[['pcc', 'rel', 'ceil']].mean()
        g = g.assign(model=m, predictor=comp, scale=SCALE[m]).reset_index()
        nrow.append(g)
NP = pd.concat(nrow)
NP['npcc'] = np.where(NP.rel >= MIN_REL, NP.pcc / NP.ceil, np.nan)
NP.to_csv(f'{OUT}/npcc_model.csv', index=False, float_format='%.5f')

# ---------------- (4) Moran's I vs accuracy, controlled (gene level, as Fig. 4b)
mor = pd.read_csv(f'{SCI}/figures/fig5/fig5_moran_section.csv').groupby('gene').moran.mean()
c1 = CEIL[CEIL.scale == 'cpm_panel_ln'].groupby('gene')[['rel', 'ceil', 'mean_x', 'detect']].mean()
mod = NP[NP.predictor == 'Model'].pivot(index='gene', columns='model', values='pcc').mean(1).rename('pcc_models')
nmod = NP[NP.predictor == 'Model'].pivot(index='gene', columns='model', values='npcc').mean(1).rename('npcc_models')
rid = NP[(NP.predictor == 'Ridge local') & (NP.model == 'TRIPLEX')].set_index('gene').pcc.rename('pcc_ridge')
G = pd.concat([mor, c1, mod, nmod, rid], axis=1).dropna(subset=['moran', 'pcc_models', 'rel'])


def partial_spearman(y, x, Z):
    Zr = np.column_stack([np.ones(len(y))] + [rankdata(z) for z in Z.T])
    res = lambda v: rankdata(v) - Zr @ np.linalg.lstsq(Zr, rankdata(v), rcond=None)[0]
    return float(np.corrcoef(res(y), res(x))[0, 1])


def boot(fn, n, B=1000, seed=7):
    rng = np.random.default_rng(seed)
    v = [fn(rng.integers(0, n, n)) for _ in range(B)]
    return np.nanpercentile(v, [2.5, 97.5])


crow = []
for ycol in ('pcc_models', 'pcc_ridge'):
    y, x = G[ycol].to_numpy(), G.moran.to_numpy()
    Z = G[['mean_x', 'detect', 'rel']].to_numpy()
    r0 = spearmanr(x, y).statistic
    lo0, hi0 = boot(lambda i: spearmanr(x[i], y[i]).statistic, len(y))
    rp = partial_spearman(y, x, Z)
    lo, hi = boot(lambda i: partial_spearman(y[i], x[i], Z[i]), len(y))
    crow += [dict(predictor=ycol, analysis='spearman', rho=r0, lo=lo0, hi=hi0, n=len(y)),
             dict(predictor=ycol, analysis='partial (mean, detection, reliability)', rho=rp, lo=lo, hi=hi, n=len(y))]
    dec = pd.qcut(G.mean_x, 10, labels=False)
    for q in range(10):
        s = dec == q
        crow.append(dict(predictor=ycol, analysis=f'decile {q + 1} of mean expression',
                         rho=spearmanr(G.moran[s], G[ycol][s]).statistic, lo=np.nan, hi=np.nan, n=int(s.sum())))
# disattenuated: Moran's I of the signal (I / rel) vs noise-normalised PCC, genes with rel >= MIN_REL
H = G[(G.rel >= MIN_REL)].dropna(subset=['npcc_models'])
xs, ys = (H.moran / H.rel).to_numpy(), H.npcc_models.to_numpy()
lo, hi = boot(lambda i: spearmanr(xs[i], ys[i]).statistic, len(ys))
crow.append(dict(predictor='npcc_models', analysis='disattenuated: I/rel vs PCC/ceiling',
                 rho=spearmanr(xs, ys).statistic, lo=lo, hi=hi, n=len(ys)))
MC = pd.DataFrame(crow)
MC.to_csv(f'{OUT}/moran_controls.csv', index=False, float_format='%.4f')
G.to_csv(f'{OUT}/gene_level.csv', float_format='%.5f')

# ---------------- (5) per patient
pm = pa[pa.comparator == 'Model'].groupby(['patient', 'gene']).pcc.mean()
pr = pa[(pa.comparator == 'Ridge local') & (pa.model == 'TRIPLEX')].set_index(['patient', 'gene']).pcc
c1p = CEIL[CEIL.scale == 'cpm_panel_ln'].set_index(['patient', 'gene'])
PP = pd.concat([pm.rename('pcc_models'), pr.rename('pcc_ridge'), c1p[['rel', 'ceil']]], axis=1).reset_index()
depth = pd.Series({P: np.median(COUNTS[P][0].sum(1)) for P in PAT}, name='median_panel_depth')
PS = PP.groupby('patient')[['pcc_models', 'pcc_ridge', 'rel', 'ceil']].median().join(depth)
PS['ridge_frac_ceil'] = PP.assign(f=PP.pcc_ridge / PP.ceil).query('rel >= @MIN_REL').groupby('patient').f.median()
PS['models_frac_ceil'] = PP.assign(f=PP.pcc_models / PP.ceil).query('rel >= @MIN_REL').groupby('patient').f.median()
PS.to_csv(f'{OUT}/ceiling_patient.csv', float_format='%.4f')

# ---------------- print summary
pd.set_option('display.width', 200)
print('\n== (1) ceiling, scale 1: per-gene mean over patients')
s1 = c1
print(f"median ceiling {s1.ceil.median():.3f}; median reliability {s1.rel.median():.3f}; "
      f"genes with rel < {MIN_REL}: {(s1.rel < MIN_REL).sum()} of {len(s1)}")
for k, v in GSETS.items():
    print(f"   {k:18s} n={len(v):3d}  median ceiling {s1.loc[v].ceil.median():.3f}  rel {s1.loc[v].rel.median():.3f}")
print('\n== (3) PCC / ceiling, median over genes with rel >= 0.1, own scale')
print(NP.groupby(['model', 'predictor']).agg(pcc=('pcc', 'median'), ceil=('ceil', 'median'),
                                             npcc=('npcc', 'median'),
                                             n=('npcc', lambda v: v.notna().sum())).round(3).unstack().to_string())
print('\n== (2) within invasive cancer, scale 1: reliability (mean over patients)')
tg = TUM[(TUM.scale == 'cpm_panel_ln') & (TUM.level == 'gene')].groupby('unit').rel.mean()
for k, v in GSETS.items():
    print(f"   genes {k:18s} median rel {tg.loc[v].median():.3f}; median ceiling {np.sqrt(tg.loc[v]).median():.3f}")
print(PROG.groupby(['programme']).agg(rel=('rel', 'mean'), ceil=('ceil', 'mean'), models=('model_pcc', 'mean'),
                                      models_min=('model_pcc', 'min'), models_max=('model_pcc', 'max'),
                                      ridge=('ridge_pcc', 'mean')).round(3).to_string())
print(TUM[(TUM.level == 'programme') & (TUM.scale == 'cpm_panel_ln')].pivot(index='patient', columns='unit',
                                                                         values='rel').round(2).to_string())
print('\n== (4) Moran controls'); print(MC.round(3).to_string())
print('\n== (5) per patient'); print(PS.round(3).to_string())


# ---------------- LaTeX: supplementary/tableS_noise.tex
def f2(x, d=3):
    return '---' if pd.isna(x) else (f'${x:.{d}f}$' if x >= 0 else f'$-{abs(x):.{d}f}$')


a = NP.groupby(['model', 'predictor']).agg(pcc=('pcc', 'median'), ceil=('ceil', 'median'), npcc=('npcc', 'median'),
                                           n=('npcc', lambda v: int(v.notna().sum()))).unstack()
la = []
for m in MODELS:
    la.append(' & '.join([m, str(SCALE_NO[SCALE[m]]), f2(a.loc[m, ('ceil', 'Model')]), f2(a.loc[m, ('pcc', 'Model')]),
                          f2(a.loc[m, ('npcc', 'Model')]), f2(a.loc[m, ('pcc', 'Ridge local')]),
                          f2(a.loc[m, ('npcc', 'Ridge local')]), str(a.loc[m, ('n', 'Model')])]) + r' \\')
PROG['m_frac'] = PROG.model_pcc / PROG.ceil; PROG['r_frac'] = PROG.ridge_pcc / PROG.ceil
b = PROG.groupby('programme').agg(models=('model_pcc', 'mean'), lo=('model_pcc', 'min'), hi=('model_pcc', 'max'),
                                  ridge=('ridge_pcc', 'mean'), mf=('m_frac', 'mean'), rf=('r_frac', 'mean'))
t1 = TUM[(TUM.scale == 'cpm_panel_ln')]
gl = t1[t1.level == 'gene'].groupby('unit').rel.mean()
pl = t1[t1.level == 'programme'].groupby('unit').rel.mean()
lb = []
for k in GSETS:
    lb.append(' & '.join([k, str(len(GSETS[k])), f2(np.sqrt(gl.loc[GSETS[k]]).median()), f2(pl.loc[k], 2),
                          f2(np.sqrt(pl.loc[k])), f"{f2(b.loc[k, 'models'])} ({b.loc[k, 'lo']:.2f}--{b.loc[k, 'hi']:.2f})",
                          f2(b.loc[k, 'ridge']), f2(b.loc[k, 'mf'], 2), f2(b.loc[k, 'rf'], 2)]) + r' \\')
lc = []
for P in PAT:
    r = PS.loc[P]
    lc.append(' & '.join([P, f'{r.median_panel_depth:.0f}', f2(r.rel, 2), f2(r.ceil), f2(r.pcc_models),
                          f2(r.models_frac_ceil, 2), f2(r.pcc_ridge), f2(r.ridge_frac_ceil, 2)]) + r' \\')
MCi = MC.set_index(['predictor', 'analysis'])
dec = MC[MC.analysis.str.startswith('decile')].groupby('predictor').rho.agg(['min', 'max'])
ld = []
for ycol, name in (('pcc_models', 'Deep learning models (mean)'), ('pcc_ridge', 'Ridge (UNI, local)')):
    s0 = MCi.loc[(ycol, 'spearman')]; sp = MCi.loc[(ycol, 'partial (mean, detection, reliability)')]
    ld.append(' & '.join([name, f"{s0.rho:.2f} [{s0.lo:.2f}, {s0.hi:.2f}]", f"{sp.rho:.2f} [{sp.lo:.2f}, {sp.hi:.2f}]",
                          f"{dec.loc[ycol, 'min']:.2f}--{dec.loc[ycol, 'max']:.2f}"]) + r' \\')
dd = MCi.loc[('npcc_models', 'disattenuated: I/rel vs PCC/ceiling')]

tex = r"""\begin{table}[p]
\centering
\small
\caption{\textbf{Measurement-noise ceiling.}
Each spot's counts were split into two halves by binomial thinning, $c_1 \sim \mathrm{Binomial}(c, 1/2)$ and
$c_2 = c - c_1$, which are independent given the spot's true expression under Poisson sampling. Each half was
normalised with its own depth on the stated scale, and the per-gene PCC between the halves, $r_{1/2}$, was computed like
the headline PCC (spots of a held-out patient pooled) and averaged over five thinning seeds. The reliability of
full-depth data is $\rho = 2r_{1/2}/(1 + r_{1/2})$ (Spearman--Brown; 0 if $r_{1/2} \le 0$), and the ceiling,
$\sqrt{\rho}$, is the PCC that a perfect predictor of the true expression would reach against the measured data.
Thinning removes Poisson sampling noise only, so the ceiling is an upper bound. On scale~5, ST-Net's per-spot
denominator was thinned in proportion to each half's depth.
\textbf{(a)} Per model, on the model's scale: median over genes of the ceiling and of the per-gene PCC of the model and
of ridge on UNI features; PCC/ceiling, median over the genes with $\rho \ge """ + f'{MIN_REL}' + r"""$ ($n$).
\textbf{(b)} Within invasive-cancer spots of the annotated sections, scale~1. Genes, median per-gene ceiling. Programme
score, per spot the mean over the group's genes of each gene's $z$-score across the region's spots; its reliability
and ceiling, and the PCC of the models' and ridge's programme scores with the measured score (each on its own scale;
mean over models, range in parentheses), as a fraction of the ceiling on that scale. Groups as in
Supplementary Table~S4.
\textbf{(c)} Per held-out patient, scale~1 ceilings; PCC, median over genes (models, mean of the eight models' per-gene
PCC; ridge on scale~1).
\textbf{(d)} Spearman correlation across the 833 genes between Moran's $I$ and per-gene PCC (Fig.~4b of the main text),
without and with control for log mean expression, detection rate and reliability (partial Spearman), and within
deciles of mean expression; 95\% bootstrap intervals over genes. Correlation between Moran's $I$ divided by
reliability and PCC divided by the ceiling (genes with $\rho \ge """ + f'{MIN_REL}' + r"""$, $n = """ + f'{int(dd.n)}' + r"""$):
$""" + f'{dd.rho:.2f}' + r"""$ [""" + f'{dd.lo:.2f}, {dd.hi:.2f}' + r"""].}
\label{tab:noise}
\vspace{0.5em}
\textbf{(a)}\\[0.3em]
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lccccccc@{}}
\toprule
 & & & \multicolumn{2}{c}{Model} & \multicolumn{2}{c}{Ridge (local)} & \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Model & Scale & Ceiling & PCC & PCC/ceiling & PCC & PCC/ceiling & $n$ \\
\midrule
""" + '\n'.join(la) + r"""
\bottomrule
\end{tabular}}

\vspace{1em}
\textbf{(b)}\\[0.3em]
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & & Genes & \multicolumn{2}{c}{Programme score} & \multicolumn{2}{c}{PCC} & \multicolumn{2}{c}{PCC/ceiling} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}
Group & Genes & ceiling & Reliability & Ceiling & Models & Ridge & Models & Ridge \\
\midrule
""" + '\n'.join(lb) + r"""
\bottomrule
\end{tabular}}

\vspace{1em}
\textbf{(c)}\\[0.3em]
\begin{tabular}{@{}lccccccc@{}}
\toprule
 & Median & & & \multicolumn{2}{c}{Models} & \multicolumn{2}{c}{Ridge} \\
\cmidrule(lr){5-6}\cmidrule(l){7-8}
Patient & panel depth & Reliability & Ceiling & PCC & PCC/ceiling & PCC & PCC/ceiling \\
\midrule
""" + '\n'.join(lc) + r"""
\bottomrule
\end{tabular}

\vspace{1em}
\textbf{(d)}\\[0.3em]
\begin{tabular}{@{}lccc@{}}
\toprule
 & Spearman $\rho$ & Partial $\rho$ & $\rho$ within deciles \\
\midrule
""" + '\n'.join(ld) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(f'{TEX}/tableS_noise.tex', 'w').write(tex)
print('wrote', f'{TEX}/tableS_noise.tex')
