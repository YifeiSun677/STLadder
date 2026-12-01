"""Loaders for the annotated section of each held-out patient: (pred, truth, spot_id, genes) per patient,
for every deep model (mirroring results_4_models/baseline_figs/scripts/build_plot_data.py) and for ridge runs.
Shared by build_tableS_regions.py and noise_ceiling.py."""
import glob
import os
import sys

import numpy as np
import pandas as pd

SCI = '/Users/yifei/Documents/science'
sys.path.insert(0, f'{SCI}/st_benching')
from ridge import data  # noqa: E402

R = f'{SCI}/results_4_models'
PAT = list('ABCDEFGH')
ANN = {'A': 'A1', 'B': 'B1', 'C': 'C1', 'D': 'D1', 'E': 'E1', 'F': 'F1', 'G': 'G2', 'H': 'H1'}
MODELS = ['HisToGene', 'Hist2ST', 'ST-Net', 'DeepPT', 'BLEEP', 'TRIPLEX', 'Path2Space', 'STFlow']
SCALE = {'TRIPLEX': 'cpm_panel_ln', 'BLEEP': 'cpm_panel_ln', 'STFlow': 'cp10k_panel_log10',
         'HisToGene': 'cp10k_panel_log10', 'DeepPT': 'cp10k_full_log10', 'Path2Space': 'mediannorm_panel_ln',
         'Hist2ST': 'cp10k_panel_log10', 'ST-Net': 'stnet_lognorm'}
SCALE_NO = {'cpm_panel_ln': 1, 'cp10k_panel_log10': 2, 'cp10k_full_log10': 3, 'mediannorm_panel_ln': 4,
            'stnet_lognorm': 5}


def labels_for(sec):
    df = pd.read_csv(f'{SCI}/her2st/data/ST-pat/lbl/{sec}_labeled_coordinates.tsv', sep='\t').dropna(
        subset=['x', 'y', 'label'])
    return {f'{int(round(x))}x{int(round(y))}': str(l) for x, y, l in zip(df.x, df.y, df.label)}


LBL = {P: labels_for(s) for P, s in ANN.items()}


def load_npz(f):
    z = np.load(f, allow_pickle=True)
    return (z['pred'].astype(float), z['truth'].astype(float),
            np.array([data.norm_spot_id(s) for s in z['spot_id']]), [str(g) for g in z['genes']])


def ridge_ann(tag):
    return {P: load_npz(f'{R}/ridge/{tag}/fold_{P}/preds/{ANN[P]}.npz') for P in PAT}


# ---------------- loaders for the deep models' annotated sections (mirror build_plot_data.py)
GENES = data.load_panel(f'{SCI}/st_benching/panels/panel_833.txt')
BLEEP_DIR = f'{R}/baseline_figs/scripts/bleep_extract/bleep_out/runs/bleep_lopo_e10'
DEEPPT_EPOCH = dict(A=74, B=62, C=66, D=59, E=76, F=65, G=67, H=67)


def ann_from_files(files):
    out = {}
    for f in files:
        z = np.load(f, allow_pickle=True)
        if 'predictions' in z:                                   # ST-Net layout
            P = str(z['patient'][0]); sec = np.array([P + str(s) for s in z['section']])
            sid = np.array([f'{int(x)}x{int(y)}' for x, y in z['coord']])
            pred, truth, genes = z['predictions'], z['counts'], [str(g) for g in z['gene_names']]
        else:
            name = os.path.basename(f)[:-4]; P = name[0]
            if name != ANN[P]:
                continue
            sec = np.full(len(z['pred']), name)
            sid = np.array([data.norm_spot_id(s) for s in z['spot_id']])
            pred, truth, genes = z['pred'], z['truth'], [str(g) for g in z['genes']]
        m = sec == ANN[P]
        out[P] = (pred[m].astype(float), truth[m].astype(float), sid[m], genes)
    return out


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
        m = sec == ANN[P]
        out[P] = (z['counts'][m].astype(float), T[m].astype(float),
                  np.array([data.norm_spot_id(s) for s in z['spot_id'][m]]), GENES)
    return out


def ann_histogene():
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


ANN_SRC = {
    'TRIPLEX': lambda: ann_from_files(sorted(glob.glob(f'{R}/triplex/triplex_lopo_833_e20/fold_*/preds/*.npz'))),
    'STFlow': lambda: ann_from_files(sorted(glob.glob(f'{R}/stflow/stflow_lopo_833_normtarget_e20/fold*/preds/*.npz'))),
    'Hist2ST': lambda: ann_from_files(sorted(glob.glob(f'{R}/hist2st/hist2st_lopo_833_cp10k/fold*/preds/*.npz'))),
    'Path2Space': lambda: ann_from_files(sorted(glob.glob(f'{R}/path2space/path2space_lopo_833/preds/*.npz'))),
    'ST-Net': lambda: ann_from_files([f'{R}/stnet/{P}_25.npz' for P in PAT]),
    'BLEEP': ann_bleep, 'DeepPT': ann_deeppt, 'HisToGene': ann_histogene,
}


