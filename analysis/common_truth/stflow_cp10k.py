"""STFlow per-gene PCC/CCC per held-out patient (sections pooled) -> common_truth/stflow_cp10k_per_gene.csv.

Since 2026-11-27 the paper's STFlow is the run TRAINED on ln(1 + CP10k over the panel)
(stflow_lopo_833_normtarget_e20; the same checkpoints as the He et al. and TCGA arms), so mode 'cp10k' is
scored directly on its own target. Its truth equals the old run's truth converted to panel CP10k
(checked: max |diff| < 1e-6), so earlier tables stay comparable.
mode 'raw' and 'cp10k_from_raw' keep the old raw-count run (stflow_lopo_833_hest112_e90) for reference.
Run from results_4_models/.
"""
import numpy as np, glob, csv, sys
sys.path.insert(0, '/Users/yifei/Documents/science/st_benching/stflow')
from norm_target import panel_cp10k_log1p

NEW = 'stflow/stflow_lopo_833_normtarget_e20'   # trained on ln CP10k (panel): the paper's STFlow
OLD = 'stflow/stflow_lopo_833_hest112_e90'      # trained on ln raw counts: kept for reference


def pcc_ccc(p, t):
    pm, tm = p.mean(0), t.mean(0); pc, tc = p - pm, t - tm
    cov = (pc * tc).mean(0); vp = (pc ** 2).mean(0); vt = (tc ** 2).mean(0)
    with np.errstate(all='ignore'):
        pcc = cov / np.sqrt(vp * vt); ccc = 2 * cov / (vp + vt + (pm - tm) ** 2)
    pcc[(vp == 0) | (vt == 0)] = np.nan
    return pcc, ccc


def pooled(run):
    for fd in sorted(glob.glob(run + '/fold*')):
        pat = fd.split('_')[-1]
        P, T = [], []
        for f in sorted(glob.glob(fd + '/preds/*.npz')):
            z = np.load(f, allow_pickle=True); P.append(z['pred']); T.append(z['truth']); genes = z['genes']
        yield pat, genes, np.vstack(P).astype(np.float64), np.vstack(T).astype(np.float64)


rows = []
for pat, genes, P, T in pooled(NEW):
    pcc, ccc = pcc_ccc(P, T)
    rows += [('cp10k', pat, str(g), a, b) for g, a, b in zip(genes, pcc, ccc)]
for pat, genes, P, T in pooled(OLD):
    for mode in ('raw', 'cp10k_from_raw'):
        if mode == 'raw':
            p, t = P, T
        else:
            p = panel_cp10k_log1p(np.clip(np.expm1(P), 0, None)).astype(np.float64)
            t = panel_cp10k_log1p(np.clip(np.expm1(T), 0, None)).astype(np.float64)
        pcc, ccc = pcc_ccc(p, t)
        rows += [(mode, pat, str(g), a, b) for g, a, b in zip(genes, pcc, ccc)]
with open('common_truth/stflow_cp10k_per_gene.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['mode', 'patient', 'gene', 'pcc', 'ccc']); w.writerows(rows)
