"""Tidy per-gene PCC tables for the baseline-comparison figures.
Definition (headline): per gene, Pearson r over the held-out patient's spots with
its sections pooled; one value per (patient, gene).
  pcc_all.csv  model vs its ridge twins, all sections, each model's native target
  pcc_ann.csv  model vs region_mean, the patient's one annotated section, same target
"""
import sys, glob, os, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, '/Users/yifei/Documents/science/st_benching')
from ridge.solver import gene_pcc
from ridge import data
R = '/Users/yifei/Documents/science/results_4_models'
OUT = os.path.dirname(os.path.abspath(__file__))
PAT = list('ABCDEFGH')
ANN = {'A': 'A1', 'B': 'B1', 'C': 'C1', 'D': 'D1', 'E': 'E1', 'F': 'F1', 'G': 'G2', 'H': 'H1'}

# ---------------- all sections: model (native table) + ridge twins (pooled from preds)
nat = pd.read_csv(f'{R}/common_truth/per_gene.csv.gz')
nat = nat[nat.footing == 'native'][['model', 'patient', 'gene', 'pcc']]
# STFlow (since 2026-11-27): the run trained on ln CP10k over the panel (stflow_lopo_833_normtarget_e20),
# scored on its own target -- stflow_cp10k_per_gene.csv mode 'cp10k' (see common_truth/stflow_cp10k.py).
CT = f'{R}/common_truth'
st = pd.read_csv(f'{CT}/stflow_cp10k_per_gene.csv')
nat = pd.concat([nat[nat.model != 'STFlow'],
                 st[st['mode'] == 'cp10k'].assign(model='STFlow')[['model', 'patient', 'gene', 'pcc']]])
# Same baseline for every model: UNI ridge, run on that model's own (native) scale.
# STFlow's ln cp10k has the same PCC as the log10 cp10k ridge run (log base is a constant factor).
SCALE = {'TRIPLEX': 'cpm_panel_ln', 'BLEEP': 'cpm_panel_ln', 'STFlow': 'cp10k_panel_log10',
         'HisToGene': 'cp10k_panel_log10', 'DeepPT': 'cp10k_full_log10',
         'Path2Space': 'mediannorm_panel_ln',
         # Hist2ST retrained 2026-11-17/18 on log10 CP10k over the panel (run.json norm = "cp10k"), so its
         # baselines move from median-norm to the cp10k_panel_log10 ridge runs (same scale as HisToGene).
         'Hist2ST': 'cp10k_panel_log10',
         'ST-Net': 'stnet_lognorm'}
HIST2ST_RUN = f'{R}/hist2st/hist2st_lopo_833_cp10k'

def pooled_from_preds(pattern):
    secs = {}
    for f in sorted(glob.glob(pattern)):
        z = np.load(f, allow_pickle=True)
        secs[os.path.basename(f)[:-4]] = (z['pred'], z['truth'], [str(g) for g in z['genes']])
    rows = []
    for P in PAT:
        ks = [k for k in secs if k[0] == P]
        r = gene_pcc(np.vstack([secs[k][0] for k in ks]), np.vstack([secs[k][1] for k in ks]))
        rows.append(pd.DataFrame(dict(patient=P, gene=secs[ks[0]][2], pcc=r)))
    return pd.concat(rows)

# The retrained Hist2ST is not in common_truth/per_gene.csv.gz (that holds the old run): score it from its preds.
nat = pd.concat([nat[nat.model != 'Hist2ST'],
                 pooled_from_preds(f'{HIST2ST_RUN}/fold*/preds/*.npz').assign(model='Hist2ST')])
# check: its truth must equal the ridge cp10k_panel_log10 truth, or the pairing is on different scales
_h = np.load(f'{HIST2ST_RUN}/fold00_A/preds/A1.npz', allow_pickle=True)
_r = np.load(f'{R}/ridge/ridge_uni_hest112_local_cp10k_panel_log10/fold_A/preds/A1.npz', allow_pickle=True)
_hs = pd.DataFrame(_h['truth'], index=[data.norm_spot_id(s) for s in _h['spot_id']], columns=[str(g) for g in _h['genes']])
_rs = pd.DataFrame(_r['truth'], index=[data.norm_spot_id(s) for s in _r['spot_id']], columns=[str(g) for g in _r['genes']])
_d = np.abs(_hs.loc[_rs.index, _rs.columns].values - _rs.values).max()
print('Hist2ST truth vs ridge cp10k_panel_log10 truth (A1), max |diff|:', _d)
assert _d < 1e-4, 'Hist2ST and its ridge baseline are not on the same scale'

cache, rows, pending = {}, [], []
for m, scale in SCALE.items():
    rows.append(nat[nat.model == m].assign(comparator='Model'))
    for ctx, lab in (('local', 'Ridge local'), ('ring1', 'Ridge + context')):   # context = spot + ring 1 (8 neighbours)
        tag = f'ridge_uni_hest112_{ctx}_{scale}'
        if tag not in cache:
            files = glob.glob(f'{R}/ridge/{tag}/fold_*/preds/*.npz')
            cache[tag] = pooled_from_preds(f'{R}/ridge/{tag}/fold_*/preds/*.npz') if files else None
        if cache[tag] is None:
            pending.append((m, lab, tag))
            continue
        rows.append(cache[tag].assign(model=m, comparator=lab))
pcc_all = pd.concat(rows)
pcc_all['scale'] = pcc_all.model.map(SCALE)
pcc_all.to_csv(f'{OUT}/pcc_all.csv', index=False)
pd.DataFrame(pending, columns=['model', 'comparator', 'tag']).to_csv(f'{OUT}/ridge_pending.csv', index=False)
print('ridge runs not here yet (run on RunPod):', sorted({t for _, _, t in pending}))

# ---------------- annotated sections: model vs region_mean in the model's OWN truth
def labels_for(sec):
    df = pd.read_csv(f'/Users/yifei/Documents/science/her2st/data/ST-pat/lbl/{sec}_labeled_coordinates.tsv',
                     sep='\t').dropna(subset=['x', 'y', 'label'])
    return {f'{int(round(x))}x{int(round(y))}': str(l) for x, y, l in zip(df.x, df.y, df.label)}
LBL = {P: labels_for(s) for P, s in ANN.items()}

def ann_from_files(files):
    """files -> {P: (pred, truth, spot_ids, genes)} restricted to the annotated section."""
    out = {}
    for f in files:
        z = np.load(f, allow_pickle=True)
        if 'predictions' in z:                                   # ST-Net layout
            P = str(z['patient'][0]); sec = np.array([P + str(s) for s in z['section']])
            sid = np.array([f'{int(x)}x{int(y)}' for x, y in z['coord']])
            pred, truth, genes = z['predictions'], z['counts'], [str(g) for g in z['gene_names']]
        else:
            sec_name = os.path.basename(f)[:-4]; P = sec_name[0]
            if sec_name != ANN[P]:
                continue
            sec = np.full(len(z['pred']), sec_name)
            sid = np.array([data.norm_spot_id(s) for s in z['spot_id']])
            pred, truth, genes = z['pred'], z['truth'], [str(g) for g in z['genes']]
        m = sec == ANN[P]
        out[P] = (pred[m].astype(float), truth[m].astype(float), sid[m], genes)
    return out

GENES = data.load_panel('/Users/yifei/Documents/science/st_benching/panels/panel_833.txt')
BLEEP_DIR = os.path.join(OUT, 'bleep_extract/bleep_out/runs/bleep_lopo_e10')   # from bleep_results.tar.gz
DEEPPT_EPOCH = dict(A=74, B=62, C=66, D=59, E=76, F=65, G=67, H=67)   # epochs that reproduce per_gene.csv.gz

def ann_bleep():
    out = {}
    for P in PAT:
        z = np.load(f'{BLEEP_DIR}/{P}/preds.npz', allow_pickle=True)
        sec = np.array([k.split(':')[0] for k in z['query_keys']])
        sid = np.array([data.norm_spot_id(k) for k in z['query_keys']])
        m = sec == ANN[P]
        out[P] = (z['pred'][m].astype(float), z['truth'][m].astype(float), sid[m], [str(g) for g in z['genes']])
    return out

def ann_deeppt():
    out = {}
    for P in PAT:
        z = np.load(f'{R}/deeppt/deeppt_833_raw/preds/{P}/{P}_{DEEPPT_EPOCH[P]}.npz', allow_pickle=True)
        secs = sorted(s[:-4] for s in os.listdir(f'{R}/deeppt/targets') if s.startswith(P))
        T = np.concatenate([np.load(f'{R}/deeppt/targets/{s}.npy') for s in secs])
        sec = np.array([str(s) for s in z['section']])
        assert list(dict.fromkeys(sec)) == secs, f'DeepPT {P}: section order differs from targets'
        m = sec == ANN[P]
        out[P] = (z['counts'][m].astype(float), T[m].astype(float),
                  np.array([data.norm_spot_id(s) for s in z['spot_id'][m]]), GENES)
    return out

def ann_histogene():
    """HisToGene stores pixel coords in another scale, so spots are matched to TRIPLEX's
    rows by truth (cpm_panel_ln -> cp10k_panel_log10); identical rows are split by position."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    out = {}
    for i, P in enumerate(PAT):
        z = np.load(f'{R}/histogene/htg_her2st_833_lopo_fold{i}.npz', allow_pickle=True)
        m = z['section'] == ANN[P]
        H, C = z['truth'][m].astype(float), z['coords'][m].astype(float)
        t = np.load(f'{R}/triplex/triplex_lopo_833_e20/fold_{P}/preds/{ANN[P]}.npz', allow_pickle=True)
        E = np.log10(1 + np.expm1(t['truth'].astype(float)) / 100)
        De = cdist(H, E)
        nn = De.argmin(1); uniq = np.bincount(nn, minlength=len(E))[nn] == 1
        X = np.c_[C, np.ones(len(C))]
        A, *_ = np.linalg.lstsq(X[uniq], t['coords'][nn[uniq]].astype(float), rcond=None)
        cost = (De > 1e-4) * 1e6 + cdist(X @ A, t['coords'].astype(float))
        r, c = linear_sum_assignment(cost)
        assert (De[r, c] < 1e-4).all(), f'HisToGene {P}: unmatched spots'
        sid = np.empty(len(H), dtype=object); sid[r] = [data.norm_spot_id(s) for s in t['spot_id'][c]]
        out[P] = (z['pred'][m].astype(float), H, sid, [str(g) for g in z['genes']])
    return out

sys.path.insert(0, '/Users/yifei/Documents/science/st_benching/stflow')
from norm_target import panel_cp10k_log1p
def to_cp10k(A):
    """STFlow raw ln counts -> ln cp10k over the panel (depth removed), pred and truth alike."""
    f = lambda x: panel_cp10k_log1p(np.clip(np.expm1(x), 0, None)).astype(float)
    return {P: (f(p), f(t), s, g) for P, (p, t, s, g) in A.items()}

ANN_SRC = {
    'TRIPLEX': lambda: ann_from_files(sorted(glob.glob(f'{R}/triplex/triplex_lopo_833_e20/fold_*/preds/*.npz'))),
    'STFlow': lambda: ann_from_files(sorted(glob.glob(f'{R}/stflow/stflow_lopo_833_normtarget_e20/fold*/preds/*.npz'))),
    'Hist2ST': lambda: ann_from_files(sorted(glob.glob(f'{R}/hist2st/hist2st_lopo_833_cp10k/fold*/preds/*.npz'))),
    'Path2Space': lambda: ann_from_files(sorted(glob.glob(f'{R}/path2space/path2space_lopo_833/preds/*.npz'))),
    'ST-Net': lambda: ann_from_files([f'{R}/stnet/{P}_25.npz' for P in PAT]),
    'BLEEP': ann_bleep, 'DeepPT': ann_deeppt, 'HisToGene': ann_histogene,
}
rows = []
for m, loader in ANN_SRC.items():
    A = loader()
    assert sorted(A) == PAT, (m, sorted(A))
    lab = {P: np.array([LBL[P].get(s) for s in A[P][2]], dtype=object) for P in PAT}
    for P in PAT:
        pred, truth, sid, genes = A[P]
        keep = np.array([l is not None for l in lab[P]])
        # region_mean in this model's target: label means over the other 7 patients' annotated spots
        tr_T = np.vstack([A[Q][1][lab[Q] != None] for Q in PAT if Q != P])
        tr_L = np.concatenate([lab[Q][lab[Q] != None] for Q in PAT if Q != P])
        means = {l: tr_T[tr_L == l].mean(0) for l in set(tr_L)}
        rm = np.vstack([means.get(l, tr_T.mean(0)) for l in lab[P][keep]])
        rows.append(pd.DataFrame(dict(model=m, comparator='Model', patient=P, gene=genes,
                                      pcc=gene_pcc(pred[keep], truth[keep]), n_spots=int(keep.sum()))))
        rows.append(pd.DataFrame(dict(model=m, comparator='Region mean', patient=P, gene=genes,
                                      pcc=gene_pcc(rm, truth[keep]), n_spots=int(keep.sum()))))
pcc_ann = pd.concat(rows)
pcc_ann.to_csv(f'{OUT}/pcc_ann.csv', index=False)
print(pcc_ann.groupby(['model', 'patient']).n_spots.first().unstack().to_string())

# ---------------- check: annotated-section model PCC == the same section's rows in the native table?
# (only possible where the native table is section-level; here just confirm pooled-all PCC for the new loaders)
for m in ('BLEEP', 'DeepPT'):
    t = nat[(nat.model == m) & (nat.patient == 'B')].set_index('gene').pcc
    src = (np.load(f'{BLEEP_DIR}/B/preds.npz', allow_pickle=True) if m == 'BLEEP' else None)
    if m == 'BLEEP':
        r = pd.Series(gene_pcc(src['pred'], src['truth']), index=[str(g) for g in src['genes']])
        print(m, 'pooled patient B vs native table, max |diff|:', np.nanmax(np.abs(r[t.index] - t)))

# ---------------- check: STFlow's own (ln CP10k) truth == the cp10k ridge run's truth (x ln 10)
z = np.load(f'{R}/stflow/stflow_lopo_833_normtarget_e20/fold00_A/preds/A1.npz', allow_pickle=True)
zr = np.load(f'{R}/ridge/ridge_uni_hest112_local_cp10k_panel_log10/fold_A/preds/A1.npz', allow_pickle=True)
t_st = z['truth'].astype(float)
print('STFlow cp10k truth vs ridge cp10k truth (A1), max |diff|:',
      np.abs(t_st - zr['truth'] * np.log(10)).max())

# ---------------- quick check against the ridge region_mean run (cpm target, TRIPLEX truth)
chk = pcc_ann[(pcc_ann.model == 'TRIPLEX') & (pcc_ann.comparator == 'Region mean')]
print('region_mean (TRIPLEX truth) mean PCC:', round(chk.groupby('gene').pcc.mean().mean(), 4), '(ridge run: 0.0842)')
