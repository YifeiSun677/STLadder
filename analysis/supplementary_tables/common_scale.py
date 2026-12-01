"""Common-scale sensitivity analysis: every model and baseline rescored on scale 1 (ln CPM over the panel).

Each model's predictions are mapped to scale 1 with the inverse of its own transform (to_scale1). Scales 1-2 map
exactly. Scales 3-5 contain a per-spot or per-section depth the model never sees (full/panel depth ratio, section
median depth, ST-Net denominator); converting with the test spot's measured value would inject measured information
(the full/panel ratio alone correlates with scale-1 truth at median PCC 0.14), so predictions are read at the
training patients' median of that quantity. (An earlier version renormalised each spot over the panel; that adds a
per-spot offset to log-scale predictions and lowered even ridge on scale 1 from 0.135 to 0.076, so it was dropped.)
Truth: measured expression on scale 1 (the ridge run's stored truth). PCC as in the headline (sections pooled).

Baselines on scale 1:
  (A) ridge on UNI fitted on scale 1 directly (one baseline for all models);
  (B) ridge on UNI fitted on the model's own scale, then converted exactly like the model (same training target);
  region mean on scale 1 (annotated sections); train mean (PCC = 0).
Matched-encoder ridge (Fig. 5a) is converted in the same way as (B).
Outputs: results_4_models/common_scale/*.csv, supplementary/tableS_common_scale.tex
Run: python3 supplementary_src/common_scale.py
"""
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings('ignore')
os.environ.setdefault('STNET_DENOM', '/Users/yifei/Documents/science/st_benching/panels/stnet_denominator.csv')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ann_loaders import ANN, LBL, MODELS, PAT, R, SCALE, SCALE_NO, SCI  # noqa: E402
from ridge import data  # noqa: E402
from ridge.solver import gene_pcc  # noqa: E402

TEX = os.path.join(os.path.dirname(HERE), 'supplementary')
OUT = f'{R}/common_scale'
os.makedirs(OUT, exist_ok=True)
GENES = data.load_panel(f'{SCI}/st_benching/panels/panel_833.txt')
BLEEP_DIR = f'{R}/baseline_figs/scripts/bleep_extract/bleep_out/runs/bleep_lopo_e10'
DEEPPT_EPOCH = dict(A=74, B=62, C=66, D=59, E=76, F=65, G=67, H=67)
STNET_D = pd.read_csv(os.environ['STNET_DENOM']).set_index('key').denominator


# ---------------- loaders: {key 'SEC:XxY': prediction row (833, panel order)}
def reorder(pred, genes):
    genes = [str(g) for g in genes]
    if genes == GENES:
        return pred.astype(float)
    return pd.DataFrame(pred, columns=genes).reindex(columns=GENES).to_numpy(float)


def from_section_files(pattern):
    out = {}
    for f in sorted(glob.glob(pattern)):
        z = np.load(f, allow_pickle=True)
        sec = os.path.basename(f)[:-4]
        P = reorder(z['pred'], z['genes'])
        for s, row in zip(z['spot_id'], P):
            out[f'{sec}:{data.norm_spot_id(s)}'] = row
    return out


def load_stnet():
    out = {}
    for P in PAT:
        z = np.load(f'{R}/stnet/{P}_25.npz', allow_pickle=True)
        pred = reorder(z['predictions'], z['gene_names'])
        for s, (x, y), row in zip(z['section'], z['coord'], pred):
            out[f'{P}{s}:{int(x)}x{int(y)}'] = row
    return out


def load_deeppt():
    out = {}
    for P in PAT:
        z = np.load(f'{R}/deeppt/deeppt_833_raw/preds/{P}/{P}_{DEEPPT_EPOCH[P]}.npz', allow_pickle=True)
        for sec, s, row in zip(z['section'], z['spot_id'], z['counts'].astype(float)):
            out[f'{sec}:{data.norm_spot_id(s)}'] = row
    return out


def load_bleep():
    out = {}
    for P in PAT:
        z = np.load(f'{BLEEP_DIR}/{P}/preds.npz', allow_pickle=True)
        pred = reorder(z['pred'], z['genes'])
        for k, row in zip(z['query_keys'], pred):
            sec, s = str(k).split(':')
            out[f'{sec}:{data.norm_spot_id(s)}'] = row
    return out


def load_histogene():
    """HisToGene stores pixel centres in another scale: spots are matched to TRIPLEX's rows by truth (as in
    build_plot_data.py), section by section."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    out = {}
    for i, P in enumerate(PAT):
        z = np.load(f'{R}/histogene/htg_her2st_833_lopo_fold{i}.npz', allow_pickle=True)
        assert [str(g) for g in z['genes']] == GENES
        for sec in dict.fromkeys(z['section']):
            m = z['section'] == sec
            H, C = z['truth'][m].astype(float), z['coords'][m].astype(float)
            t = np.load(f'{R}/triplex/triplex_lopo_833_e20/fold_{P}/preds/{sec}.npz', allow_pickle=True)
            E = np.log10(1 + np.expm1(t['truth'].astype(float)) / 100)
            De = cdist(H, E)
            nn = De.argmin(1); uniq = np.bincount(nn, minlength=len(E))[nn] == 1
            X = np.c_[C, np.ones(len(C))]
            A, *_ = np.linalg.lstsq(X[uniq], t['coords'][nn[uniq]].astype(float), rcond=None)
            cost = (De > 1e-4) * 1e6 + cdist(X @ A, t['coords'].astype(float))
            r, c = linear_sum_assignment(cost)
            assert (De[r, c] < 1e-4).all(), f'HisToGene {sec}: unmatched spots'
            pred = z['pred'][m].astype(float)
            for ri, ci in zip(r, c):
                out[f'{sec}:{data.norm_spot_id(t["spot_id"][ci])}'] = pred[ri]
    return out


LOAD = {
    'TRIPLEX': lambda: from_section_files(f'{R}/triplex/triplex_lopo_833_e20/fold_*/preds/*.npz'),
    'STFlow': lambda: from_section_files(f'{R}/stflow/stflow_lopo_833_normtarget_e20/fold*/preds/*.npz'),
    'Hist2ST': lambda: from_section_files(f'{R}/hist2st/hist2st_lopo_833_cp10k/fold*/preds/*.npz'),
    'Path2Space': lambda: from_section_files(f'{R}/path2space/path2space_lopo_833/preds/*.npz'),
    'ST-Net': load_stnet, 'DeepPT': load_deeppt, 'BLEEP': load_bleep, 'HisToGene': load_histogene,
}
MODEL_SCALE = {m: SCALE[m] for m in MODELS}
MODEL_SCALE['STFlow'] = 'cp10k_panel_ln'                     # STFlow predicts ln(1 + CP10k), not log10

# depth quantities of every scored spot, from the measured counts: panel depth, full depth, section median depth
DEPTH = {}
for f in sorted(glob.glob(f'{R}/ridge/ridge_uni_hest112_local_cpm_panel_ln/fold_*/preds/*.npz')):
    sec = os.path.basename(f)[:-4]
    sid = [data.norm_spot_id(s) for s in np.load(f, allow_pickle=True)['spot_id']]
    df = data.read_counts_df(sec, f'{SCI}/her2st/data').loc[sid]
    dp = df.reindex(columns=GENES, fill_value=0).sum(1).to_numpy(float)
    ms = np.median(dp[dp > 0])                               # as ridge/data.py _median_scale
    for s, a, b in zip(sid, dp, df.sum(1).to_numpy(float)):
        DEPTH[f'{sec}:{s}'] = (a, b, ms)


# fold constants from the TRAINING patients only (nothing measured on the test patient enters the conversion)
_D = pd.DataFrame([(k, k[0], *v) for k, v in DEPTH.items()], columns=['key', 'patient', 'dp', 'dfull', 'ms'])
_D['stnet'] = STNET_D.reindex(_D.key).to_numpy()
CONST = {P: dict(ms=_D[_D.patient != P].groupby(_D.key.str.split(':').str[0]).ms.first().median(),
                 full_ratio=(_D.dfull / _D.dp)[(_D.patient != P) & (_D.dp > 0)].median(),
                 stnet_d=_D.stnet[_D.patient != P].median(), dp=_D.dp[_D.patient != P].median())
         for P in PAT}


def to_scale1(pred, scale, keys):
    """Map a model's prediction to scale 1, ln(1 + 1e6 c / d_panel). Scales 1-2: exact constant factors. Scales 3-5
    depend on a per-spot or per-section depth that the model never sees, so the prediction is read at the training
    patients' median of that depth (CONST): scale 4, median section depth; scale 3, median full/panel depth ratio;
    scale 5, median ST-Net denominator and panel depth."""
    c = CONST[keys[0][0]]
    with np.errstate(all='ignore'):
        if scale == 'cpm_panel_ln':
            cpm = np.expm1(pred)
        elif scale == 'cp10k_panel_log10':
            cpm = 100 * (10 ** pred - 1)
        elif scale == 'cp10k_panel_ln':
            cpm = 100 * np.expm1(pred)
        elif scale == 'mediannorm_panel_ln':
            cpm = 1e6 * np.expm1(pred) / c['ms']
        elif scale == 'cp10k_full_log10':
            cpm = 100 * (10 ** pred - 1) * c['full_ratio']
        elif scale == 'stnet_lognorm':
            cpm = 1e6 * (np.exp(pred) * c['stnet_d'] - 1) / c['dp']
        else:
            raise KeyError(scale)
    cpm = np.where(np.isfinite(cpm), np.clip(cpm, 0, None), 0)
    return np.log1p(cpm)


# ---------------- truth on scale 1, per patient (keys in the ridge run's order)
REF = f'{R}/ridge/ridge_uni_hest112_local_cpm_panel_ln'
TRUTH, KEYS = {}, {}
for P in PAT:
    T, K = [], []
    for f in sorted(glob.glob(f'{REF}/fold_{P}/preds/*.npz')):
        z = np.load(f, allow_pickle=True); sec = os.path.basename(f)[:-4]
        assert [str(g) for g in z['genes']] == GENES
        T.append(z['truth'].astype(float)); K += [f'{sec}:{data.norm_spot_id(s)}' for s in z['spot_id']]
    TRUTH[P], KEYS[P] = np.vstack(T), K


def score(pred_by_key, scale, label):
    """pooled per-patient per-gene PCC on scale 1, plus the annotated-section PCC (for the region mean)."""
    rows, arows = [], []
    for P in PAT:
        K = KEYS[P]
        missing = [k for k in K if k not in pred_by_key]
        assert not missing, f'{label} {P}: {len(missing)} spots without a prediction, e.g. {missing[:2]}'
        X = to_scale1(np.vstack([pred_by_key[k] for k in K]), scale, K)
        rows.append(pd.DataFrame(dict(patient=P, gene=GENES, pcc=gene_pcc(X, TRUTH[P]))))
        lab = np.array([LBL[P].get(k.split(':')[1]) if k.split(':')[0] == ANN[P] else None for k in K], dtype=object)
        keep = lab != None  # noqa: E711
        arows.append(pd.DataFrame(dict(patient=P, gene=GENES, pcc=gene_pcc(X[keep], TRUTH[P][keep]))))
    return pd.concat(rows), pd.concat(arows)


def ridge_keys(tag):
    return from_section_files(f'{R}/ridge/{tag}/fold_*/preds/*.npz')


def compare(mod, base):
    k = ['patient', 'gene']
    pr = mod[k + ['pcc']].rename(columns={'pcc': 'm'}).merge(base[k + ['pcc']].rename(columns={'pcc': 'b'}),
                                                              on=k).dropna()
    g = pr.groupby('gene')[['m', 'b']].mean(); d = g.m - g.b
    p = pr.groupby('patient')[['m', 'b']].mean()
    return dict(delta=d.median(), genes_won=100 * (d > 0).mean(), patients_won=int((p.m > p.b).sum()))


def med(df):
    return df.groupby('gene').pcc.mean().median()


# ---------------- check: scale 2 truth, converted, equals the scale-1 truth (exact map)
T = {}
for f in sorted(glob.glob(f'{R}/ridge/ridge_uni_hest112_local_cp10k_panel_log10/fold_A/preds/*.npz')):
    z = np.load(f, allow_pickle=True); sec = os.path.basename(f)[:-4]
    for sp, row in zip(z['spot_id'], reorder(z['truth'], z['genes'])):
        T[f'{sec}:{data.norm_spot_id(sp)}'] = row
print('truth check scale 2 -> 1, max |diff|:',
      float(np.abs(to_scale1(np.vstack([T[k] for k in KEYS['A']]), 'cp10k_panel_log10', KEYS['A']) - TRUTH['A']).max()))
print('fold constants (A):', {k: round(v, 3) for k, v in CONST['A'].items()})

# ---------------- score everything
pa = pd.read_csv(f'{R}/baseline_figs/scripts/pcc_all.csv')
pn = pd.read_csv(f'{R}/baseline_figs/scripts/pcc_ann.csv')
ridgeA_loc, _ = score(ridge_keys('ridge_uni_hest112_local_cpm_panel_ln'), 'cpm_panel_ln', 'ridge A local')
ridgeA_ctx, _ = score(ridge_keys('ridge_uni_hest112_ring1_cpm_panel_ln'), 'cpm_panel_ln', 'ridge A context')
region1 = pn[(pn.model == 'TRIPLEX') & (pn.comparator == 'Region mean')][['patient', 'gene', 'pcc']]   # scale 1
print('ridge (A) local, rescored, median PCC:', round(med(ridgeA_loc), 4), '(native scale-1 run: 0.135)')

MATCHED = {'DeepPT': [('local', 'ridge_resnet50_local_cp10k_full_log10')],
           'TRIPLEX': [('local', 'ridge_cigar_local_cpm_panel_ln'), ('context', 'ridge_cigar_full_cpm_panel_ln')],
           'Path2Space': [('local', 'ridge_ctranspath_local_mediannorm_panel_ln')],
           'STFlow': [('local', 'ridge_uni_hest112_local_cp10k_panel_log10')]}
cacheB, rows, mrows, store = {}, [], [], {}
for m in MODELS:
    mod, mod_ann = score(LOAD[m](), MODEL_SCALE[m], m)
    store[m] = mod
    nat = pa[(pa.model == m) & (pa.comparator == 'Model')]
    for ctx in ('local', 'ring1'):
        tag = f'ridge_uni_hest112_{ctx}_{SCALE[m]}'
        if tag not in cacheB:
            cacheB[tag] = score(ridge_keys(tag), SCALE[m], tag)[0]
    r = dict(model=m, native_scale=SCALE_NO[SCALE[m]], pcc_native=med(nat), pcc_common=med(mod),
             pct_pos_common=100 * (mod.groupby('gene').pcc.mean() > 0).mean())
    for lab, base in (('ridgeA_local', ridgeA_loc), ('ridgeA_context', ridgeA_ctx),
                      ('ridgeB_local', cacheB[f'ridge_uni_hest112_local_{SCALE[m]}']),
                      ('ridgeB_context', cacheB[f'ridge_uni_hest112_ring1_{SCALE[m]}']), ('region', region1)):
        c = compare(mod_ann if lab == 'region' else mod, base)
        r.update({f'{lab}_{k}': v for k, v in c.items()})
    for lab, cmp in (('native_local', 'Ridge local'), ('native_context', 'Ridge + context')):
        c = compare(nat, pa[(pa.model == m) & (pa.comparator == cmp)])
        r.update({f'{lab}_{k}': v for k, v in c.items()})
    rows.append(r)
    for ctx, tag in MATCHED.get(m, []):
        base = score(ridge_keys(tag), SCALE[m], tag)[0]
        mrows.append(dict(model=m, context=ctx, encoder_ridge=tag, **compare(mod, base)))
    print('done', m)
RES = pd.DataFrame(rows); MAT = pd.DataFrame(mrows)
# ST-Net (scale 5, ln((1 + c) / d)) keeps its pseudocount outside the depth normalisation, so its predictions mix
# predicted counts with predicted depth and have no depth-free conversion: read at the training median denominator
# it scores -0.025, with the test spot's measured denominator (which alone correlates negatively with the truth)
# 0.087. Only its comparison with ridge fitted on scale 5 and converted identically is reported (-0.009 / -0.010).
UNIDENT = ['ST-Net']
for col in [c for c in RES.columns if c.startswith(('pcc_common', 'pct_pos', 'ridgeA_', 'region_'))]:
    RES.loc[RES.model.isin(UNIDENT), col] = np.nan
RES['rank_native'] = RES.pcc_native.rank(ascending=False).astype(int)
RES['rank_common'] = RES.pcc_common.rank(ascending=False)
RES.to_csv(f'{OUT}/ladder_common_scale.csv', index=False, float_format='%.5f')
MAT.to_csv(f'{OUT}/matched_encoder_common_scale.csv', index=False, float_format='%.5f')
pd.concat([d.assign(model=m) for m, d in store.items()]).to_csv(f'{OUT}/pcc_common_scale.csv.gz', index=False)

pd.set_option('display.width', 250)
print(RES[['model', 'native_scale', 'pcc_native', 'pcc_common', 'rank_native', 'rank_common', 'pct_pos_common',
           'native_local_delta', 'ridgeA_local_delta', 'ridgeB_local_delta', 'native_local_genes_won',
           'ridgeA_local_genes_won', 'ridgeB_local_genes_won', 'native_local_patients_won', 'ridgeA_local_patients_won',
           'ridgeB_local_patients_won', 'ridgeA_context_delta', 'ridgeA_context_genes_won', 'region_delta',
           'region_genes_won', 'region_patients_won']].round(3).to_string(index=False))
ok = RES.pcc_common.notna()
print('rank agreement native vs common (7 models), Spearman:', round(spearmanr(RES.pcc_native[ok], RES.pcc_common[ok]).statistic, 3))
print(MAT.round(3).to_string(index=False))


# ---------------- LaTeX
def fd(x):
    return '---' if pd.isna(x) else (f'$-{abs(x):.3f}$' if x < 0 else f'${x:.3f}$')


def fn(x, f='{:.0f}'):
    return '---' if pd.isna(x) else f.format(x)


lines = []
for _, r in RES.iterrows():
    lines.append(' & '.join([r.model + ('$^{*}$' if r.model in UNIDENT else ''), str(r.native_scale),
                             f'{r.pcc_native:.3f}', fn(r.pcc_common, '{:.3f}'), f'{r.rank_native}',
                             fn(r.rank_common), fn(r.pct_pos_common), fd(r.region_delta), fn(r.region_genes_won),
                             fn(r.region_patients_won), fd(r.ridgeA_local_delta), fn(r.ridgeA_local_genes_won),
                             fn(r.ridgeA_local_patients_won), fd(r.ridgeB_local_delta), fn(r.ridgeB_local_genes_won),
                             fn(r.ridgeB_local_patients_won), fd(r.ridgeA_context_delta),
                             fn(r.ridgeA_context_genes_won), fn(r.ridgeA_context_patients_won)]) + r' \\')
mlines = []
NATIVE_MATCHED = {('DeepPT', 'local'): -0.015, ('TRIPLEX', 'local'): 0.013, ('TRIPLEX', 'context'): -0.001,
                  ('Path2Space', 'local'): 0.002, ('STFlow', 'local'): -0.013}
for _, r in MAT.iterrows():
    lab = 'ridge on own encoder' + (' + context' if r.context == 'context' else '')
    mlines.append(' & '.join([r.model, lab, fd(NATIVE_MATCHED[(r.model, r.context)]), fd(r.delta),
                              f'{r.genes_won:.0f}', str(r.patients_won)]) + r' \\')

tex = r"""\begin{table}[p]
\centering
\small
\caption{\textbf{All models and baselines scored on a common expression scale.}
Each model's predictions were transformed to scale~1, $\ln(1 + 10^6 c_g/d_{\mathrm{panel}})$, with the inverse of
its own transform (Table~1 of the main text) and scored against measured expression on scale~1. Scale~2 differs from
scale~1 by constant factors only. Scales~3--5 contain a depth that the model does not see (the spot's full-to-panel
depth ratio, the section's median depth and ST-Net's per-spot denominator); predictions on these scales were converted
at the median of that quantity over the training patients of each fold, so that nothing measured on the test patient
entered the conversion. Rank, among the eight models on their own scales and among the seven with a
common-scale PCC.
$^{*}$ST-Net's scale, $\ln((1 + c)/d)$, keeps the pseudocount outside the depth normalisation, so its predictions
combine predicted counts with predicted depth and cannot be converted without the spot's measured denominator, which
on its own correlates negatively with the truth. Converted at the training median it reaches a median PCC of
$-0.025$, and with the measured denominator 0.087; only its comparison with ridge fitted on scale~5 and converted
identically, which is similar either way, is shown. PCC as in the main text (sections of the held-out patient pooled,
averaged over folds), median over genes. PCC $> 0$, percentage of genes on which the
model outperforms the train mean. Region mean and ridge (UNI, local and context) were fitted on scale~1;
$\Delta$PCC, genes won and patients won as in Fig.~2 of the main text. Same-scale ridge, ridge fitted on the model's
own scale and converted to scale~1 in the same way as the model, so that both were trained on the same target.
\textbf{(b)} Each model against ridge on its own frozen encoder (Fig.~5a of the main text), both converted to
scale~1; native, the median $\Delta$PCC reported in the main text on the model's own scale.}
\label{tab:common_scale}
\vspace{0.5em}
\textbf{(a)}\\[0.3em]
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lcccccccccccccccccc@{}}
\toprule
 & & \multicolumn{2}{c}{Median PCC} & \multicolumn{2}{c}{Rank} & & \multicolumn{3}{c}{Region mean}
 & \multicolumn{3}{c}{Ridge (local), scale 1} & \multicolumn{3}{c}{Ridge (local), same scale}
 & \multicolumn{3}{c}{Ridge (context), scale 1} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){8-10}\cmidrule(lr){11-13}\cmidrule(lr){14-16}\cmidrule(l){17-19}
Model & Scale & Native & Common & Native & Common & PCC $>0$ (\%) & $\Delta$PCC & Genes (\%) & Patients
 & $\Delta$PCC & Genes (\%) & Patients & $\Delta$PCC & Genes (\%) & Patients & $\Delta$PCC & Genes (\%) & Patients \\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}}

\vspace{1em}
\textbf{(b)}\\[0.3em]
\begin{tabular}{@{}llcccc@{}}
\toprule
 & & \multicolumn{2}{c}{Median $\Delta$PCC} & & \\
\cmidrule(lr){3-4}
Model & Compared with & Native & Common & Genes won (\%) & Patients won \\
\midrule
""" + '\n'.join(mlines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(f'{TEX}/tableS_common_scale.tex', 'w').write(tex)
print('wrote', f'{TEX}/tableS_common_scale.tex')
