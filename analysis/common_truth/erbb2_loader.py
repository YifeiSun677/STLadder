"""Per-spot ERBB2 prediction + truth for each model, on each model's native footing
(the same pred/truth pair the native per_gene.csv PCC was computed on).
STFlow = the run trained on ln CP10k over the panel (stflow_lopo_833_normtarget_e20)."""
import glob, os, sys
import numpy as np
sys.path.insert(0, '/Users/yifei/Documents/science/st_benching/stflow')
from norm_target import panel_cp10k_log1p

R = '/Users/yifei/Documents/science/results_4_models'
PATIENTS = 'ABCDEFGH'
DEEPPT_EPOCH = dict(A=74, B=62, C=66, D=59, E=76, F=65, G=67, H=67)  # common_truth/deeppt_epochs.csv


def _gi(genes, g='ERBB2'):
    return list(np.asarray(genes).astype(str)).index(g)


def load(model, patient, gene='ERBB2'):
    """Return dict section -> (truth, pred) 1-D arrays for one held-out patient."""
    out = {}
    P = patient
    if model == 'ST-Net':
        z = np.load(f'{R}/stnet/{P}_25.npz')  # final epoch -- what native per_gene.csv scored
        j = _gi(z['gene_names'], gene)
        sid = np.array([f'{x}x{y}' for x, y in z['coord']])
        for s in np.unique(z['section']):
            # ST-Net also predicts spots with no measured expression; keep only the
            # spots in the truth set (Path2Space's spot_ids are exactly those)
            keep = set(np.load(f'{R}/path2space/path2space_lopo_833/preds/{P}{s}.npz',
                               allow_pickle=True)['spot_id'].astype(str))
            m = (z['section'] == s) & np.isin(sid, list(keep))
            out[f'{P}{s}'] = (z['counts'][m, j], z['predictions'][m, j])
    elif model == 'HisToGene':
        z = np.load(f'{R}/histogene/htg_her2st_833_lopo_fold{PATIENTS.index(P)}.npz')
        j = _gi(z['genes'], gene)
        for s in np.unique(z['section']):
            m = z['section'] == s
            out[str(s)] = (z['truth'][m, j], z['pred'][m, j])
    elif model in ('Hist2ST', 'STFlow'):
        run = {'Hist2ST': 'hist2st/hist2st_lopo_833_cp10k',
               'STFlow': 'stflow/stflow_lopo_833_normtarget_e20'}[model]
        for f in sorted(glob.glob(f'{R}/{run}/fold0{PATIENTS.index(P)}_{P}/preds/*.npz')):
            z = np.load(f, allow_pickle=True)
            j = _gi(z['genes'], gene)
            t, p = z['truth'], z['pred']
            # STFlow (normtarget run) is already on ln CP10k over the panel: no conversion
            out[os.path.basename(f)[:-4]] = (t[:, j], p[:, j])
    elif model == 'TRIPLEX':
        for f in sorted(glob.glob(f'{R}/triplex/triplex_lopo_833_e20/fold_{P}/preds/*.npz')):
            z = np.load(f, allow_pickle=True)
            j = _gi(z['genes'], gene)
            out[os.path.basename(f)[:-4]] = (z['truth'][:, j], z['pred'][:, j])
    elif model == 'Path2Space':
        for f in sorted(glob.glob(f'{R}/path2space/path2space_lopo_833/preds/{P}*.npz')):
            z = np.load(f, allow_pickle=True)
            j = _gi(z['genes'], gene)
            out[os.path.basename(f)[:-4]] = (z['truth'][:, j], z['pred'][:, j])
    elif model == 'BLEEP':
        z = np.load(f'{R}/bleep/runs/bleep_lopo_e10/{P}/preds.npz', allow_pickle=True)
        j = _gi(z['genes'], gene)
        sec = np.array([str(k).split(':')[0] for k in z['query_keys']])
        for s in np.unique(sec):
            m = sec == s
            out[s] = (z['truth'][m, j], z['pred'][m, j])
    elif model == 'DeepPT':
        z = np.load(f'{R}/deeppt/deeppt_833_raw/preds/{P}/{P}_{DEEPPT_EPOCH[P]}.npz', allow_pickle=True)
        genes = np.load(f'{R}/stflow/stflow_lopo_833_normtarget_e20/fold00_A/preds/A1.npz')['genes']
        j = _gi(genes, gene)
        for s in np.unique(z['section']):
            m = z['section'] == s
            out[str(s)] = (np.load(f'{R}/deeppt/targets/{s}.npy')[:, j], z['counts'][m, j])
    return out


def load_ids(model, section):
    """Spot ids ('XxY' array grid position) for load(model, section[0])[section],
    in the same row order."""
    P, s = section[0], section[1:]
    if model == 'ST-Net':
        z = np.load(f'{R}/stnet/{P}_25.npz')
        sid = np.array([f'{x}x{y}' for x, y in z['coord']])
        keep = set(np.load(f'{R}/path2space/path2space_lopo_833/preds/{section}.npz',
                           allow_pickle=True)['spot_id'].astype(str))
        return sid[(z['section'] == s) & np.isin(sid, list(keep))]
    if model == 'HisToGene':
        # HisToGene stores pixel centres only; Hist2ST stores the same centres with ids
        z = np.load(f'{R}/histogene/htg_her2st_833_lopo_fold{PATIENTS.index(P)}.npz')
        h = np.load(f'{R}/hist2st/hist2st_lopo_833_cp10k/fold0{PATIENTS.index(P)}_{P}/preds/{section}.npz',
                    allow_pickle=True)
        lut = {tuple(np.round(c).astype(int)): str(i) for c, i in zip(h['centers'], h['spot_id'])}
        return np.array([lut[tuple(np.round(c).astype(int))] for c in z['coords'][z['section'] == section]])
    if model == 'BLEEP':
        z = np.load(f'{R}/bleep/runs/bleep_lopo_e10/{P}/preds.npz', allow_pickle=True)
        k = np.array([str(q).split(':') for q in z['query_keys']])
        return k[k[:, 0] == section, 1]
    if model == 'DeepPT':
        z = np.load(f'{R}/deeppt/deeppt_833_raw/preds/{P}/{P}_{DEEPPT_EPOCH[P]}.npz', allow_pickle=True)
        return z['spot_id'][z['section'] == section].astype(str)
    run = {'Hist2ST': f'hist2st/hist2st_lopo_833_cp10k/fold0{PATIENTS.index(P)}_{P}/preds',
           'STFlow': f'stflow/stflow_lopo_833_normtarget_e20/fold0{PATIENTS.index(P)}_{P}/preds',
           'TRIPLEX': f'triplex/triplex_lopo_833_e20/fold_{P}/preds',
           'Path2Space': 'path2space/path2space_lopo_833/preds'}[model]
    return np.load(f'{R}/{run}/{section}.npz', allow_pickle=True)['spot_id'].astype(str)
