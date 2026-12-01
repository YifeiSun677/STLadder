"""Per gene: share of spot-to-spot variance explained by the pathologist's region label (eta^2), on the 8 annotated
sections, measured expression on ln CPM (scale 1). Also local-ridge (UNI) PCC within invasive-cancer spots only."""
import numpy as np, pandas as pd
from pathlib import Path
SCI = Path('/Users/yifei/Documents/science')
ANN = ['A1', 'B1', 'C1', 'D1', 'E1', 'F1', 'G2', 'H1']
RIDGE = SCI / 'results_4_models/ridge/ridge_uni_hest112_local_cpm_panel_ln'
def norm(s):
    a, b = str(s).split(':')[-1].strip().lower().split('x'); return f'{int(round(float(a)))}x{int(round(float(b)))}'
rows = []
for sec in ANN:
    z = np.load(RIDGE / f'fold_{sec[0]}' / 'preds' / f'{sec}.npz', allow_pickle=True)
    genes = z['genes'].astype(str); T = z['truth'].astype(float); P = z['pred'].astype(float)
    lab = pd.read_csv(SCI / f'her2st/data/ST-pat/lbl/{sec}_labeled_coordinates.tsv', sep='\t').dropna(subset=['x', 'y', 'label'])
    m = {f'{int(round(x))}x{int(round(y))}': l for x, y, l in zip(lab.x, lab.y, lab.label)}
    L = np.array([m.get(norm(s)) for s in z['spot_id']], dtype=object)
    keep = np.array([l is not None for l in L]); T, P, L = T[keep], P[keep], L[keep]
    tum = L == 'invasive cancer'
    for j, g in enumerate(genes):
        y = T[:, j]; sst = ((y - y.mean()) ** 2).sum()
        if sst == 0: continue
        ssb = sum(((y[L == c].mean() - y.mean()) ** 2) * (L == c).sum() for c in set(L))
        yt, pt = y[tum], P[tum, j]
        r_t = np.corrcoef(yt, pt)[0, 1] if tum.sum() > 10 and yt.std() > 0 and pt.std() > 0 else np.nan
        rows.append(dict(section=sec, gene=g, eta2=ssb / sst, ridge_pcc_tumour=r_t, n_tumour=int(tum.sum())))
d = pd.DataFrame(rows)
print(d.groupby('section').n_tumour.first().to_dict())
g = d.groupby('gene')[['eta2', 'ridge_pcc_tumour']].mean()
mp = pd.read_csv(SCI / 'supplementary_src/hallmark_panel_map.csv')
sets = {'immune/stromal (models > region mean)': ['ALLOGRAFT_REJECTION', 'INTERFERON_GAMMA_RESPONSE', 'INTERFERON_ALPHA_RESPONSE',
            'INFLAMMATORY_RESPONSE', 'IL6_JAK_STAT3_SIGNALING', 'COMPLEMENT', 'EPITHELIAL_MESENCHYMAL_TRANSITION', 'ANGIOGENESIS', 'COAGULATION'],
        'growth/metabolism (region mean > models)': ['MYC_TARGETS_V1', 'MTORC1_SIGNALING', 'CHOLESTEROL_HOMEOSTASIS'],
        'proliferation (E2F, G2M)': ['E2F_TARGETS', 'G2M_CHECKPOINT']}
print(f"{'group':45s} {'n':>4s} {'eta2 (region share)':>20s} {'ridge PCC in tumour':>20s}")
print(f"{'whole panel':45s} {len(g):4d} {g.eta2.median():20.3f} {g.ridge_pcc_tumour.median():20.3f}")
for name, ss in sets.items():
    gs = mp[mp.gs_name.isin('HALLMARK_' + s for s in ss)].gene.unique()
    x = g.loc[g.index.intersection(gs)]
    print(f"{name:45s} {len(x):4d} {x.eta2.median():20.3f} {x.ridge_pcc_tumour.median():20.3f}")
for s in sum(sets.values(), []):
    x = g.loc[g.index.intersection(mp[mp.gs_name == 'HALLMARK_' + s].gene)]
    print(f"   {s:40s} {len(x):4d} {x.eta2.median():8.3f} {x.ridge_pcc_tumour.median():8.3f}")

# --- consistency of the tumour vs non-tumour difference across the 8 patients
rows = []
for sec in ANN:
    z = np.load(RIDGE / f'fold_{sec[0]}' / 'preds' / f'{sec}.npz', allow_pickle=True)
    genes = z['genes'].astype(str); T = z['truth'].astype(float)
    lab = pd.read_csv(SCI / f'her2st/data/ST-pat/lbl/{sec}_labeled_coordinates.tsv', sep='\t').dropna(subset=['x', 'y', 'label'])
    m = {f'{int(round(x))}x{int(round(y))}': l for x, y, l in zip(lab.x, lab.y, lab.label)}
    L = np.array([m.get(norm(s)) for s in z['spot_id']], dtype=object)
    keep = np.array([l not in (None, 'undetermined') for l in L]); T, L = T[keep], L[keep]
    tum = np.isin(L, ['invasive cancer', 'cancer in situ'])
    sd = T.std(0); sd[sd == 0] = np.nan
    dz = (T[tum].mean(0) - T[~tum].mean(0)) / sd              # standardised tumour - non-tumour difference
    rows += [dict(section=sec, gene=g, dz=v) for g, v in zip(genes, dz)]
c = pd.DataFrame(rows).pivot(index='gene', columns='section', values='dz')
cons = pd.DataFrame({'mean_dz': c.mean(1), 'same_sign': (np.sign(c).eq(np.sign(c.mean(1)), axis=0)).sum(1)})
print(f"\n{'group':45s} {'median |mean dz|':>17s} {'median #patients same sign (of 8)':>34s}")
print(f"{'whole panel':45s} {cons.mean_dz.abs().median():17.2f} {cons.same_sign.median():34.1f}")
for name, ss in sets.items():
    gs = mp[mp.gs_name.isin('HALLMARK_' + s for s in ss)].gene.unique()
    x = cons.loc[cons.index.intersection(gs)]
    print(f"{name:45s} {x.mean_dz.abs().median():17.2f} {x.same_sign.median():34.1f}   share tumour-high: {(x.mean_dz>0).mean():.2f}")
