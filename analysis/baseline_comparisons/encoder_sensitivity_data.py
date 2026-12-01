"""Ridge encoder sensitivity: per-gene PCC (pooled within held-out patient) for every ridge run that
shares a target scale with a frozen-twin run (CIGAR, ResNet-50, CTransPath) plus UNI on the same scale.
Writes ../encoder_sensitivity/pcc_encoders.csv  (encoder, context, scale, patient, gene, pcc)."""
import sys, glob, os, numpy as np, pandas as pd
sys.path.insert(0, '/Users/yifei/Documents/science/st_benching')
from ridge.solver import gene_pcc
R = '/Users/yifei/Documents/science/results_4_models/ridge'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'encoder_sensitivity')
PAT = list('ABCDEFGH')
RUNS = {  # (encoder, context, scale) -> run dir
    ('UNI', 'local', 'cpm_panel_ln'): 'ridge_uni_hest112_local_cpm_panel_ln',
    ('UNI', 'ring1', 'cpm_panel_ln'): 'ridge_uni_hest112_ring1_cpm_panel_ln',
    ('CIGAR', 'local', 'cpm_panel_ln'): 'ridge_cigar_local_cpm_panel_ln',
    ('CIGAR', 'full', 'cpm_panel_ln'): 'ridge_cigar_full_cpm_panel_ln',
    ('UNI', 'local', 'cp10k_full_log10'): 'ridge_uni_hest112_local_cp10k_full_log10',
    ('UNI', 'ring1', 'cp10k_full_log10'): 'ridge_uni_hest112_ring1_cp10k_full_log10',
    ('ResNet-50', 'local', 'cp10k_full_log10'): 'ridge_resnet50_local_cp10k_full_log10',
    ('ResNet-50', 'full', 'cp10k_full_log10'): 'ridge_resnet50_full_cp10k_full_log10',
    ('UNI', 'local', 'mediannorm_panel_ln'): 'ridge_uni_hest112_local_mediannorm_panel_ln',
    ('UNI', 'ring1', 'mediannorm_panel_ln'): 'ridge_uni_hest112_ring1_mediannorm_panel_ln',
    ('CTransPath', 'local', 'mediannorm_panel_ln'): 'ridge_ctranspath_local_mediannorm_panel_ln',
    ('CTransPath', 'full', 'mediannorm_panel_ln'): 'ridge_ctranspath_full_mediannorm_panel_ln',
}
rows, truth_ref = [], {}
for (enc, ctx, scale), tag in RUNS.items():
    secs = {}
    for f in sorted(glob.glob(f'{R}/{tag}/fold_*/preds/*.npz')):
        z = np.load(f, allow_pickle=True)
        secs[os.path.basename(f)[:-4]] = (z['pred'], z['truth'], [str(g) for g in z['genes']])
    assert len(secs) == 36, (tag, len(secs))
    for P in PAT:
        ks = sorted(k for k in secs if k[0] == P)
        pr, tr = np.vstack([secs[k][0] for k in ks]), np.vstack([secs[k][1] for k in ks])
        # same truth across encoders on one scale (spot order may differ: compare sorted sums)
        key = (scale, P); s = np.sort(tr.sum(1))
        if key in truth_ref: assert len(s) == len(truth_ref[key]) and np.allclose(s, truth_ref[key], atol=1e-3), (tag, P)
        else: truth_ref[key] = s
        rows.append(pd.DataFrame(dict(encoder=enc, context=ctx, scale=scale, patient=P,
                                      gene=secs[ks[0]][2], pcc=gene_pcc(pr, tr))))
d = pd.concat(rows); d.to_csv(f'{OUT}/pcc_encoders.csv', index=False)
print(d.groupby(['scale', 'encoder', 'context']).pcc.mean().unstack().round(4))
