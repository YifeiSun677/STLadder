"""Fig 4 data, rebuilt for the retrained Hist2ST (reads only; writes into this folder).

  fig4_gene_sets.csv   per model x gene: PCC (mean over 8 folds) + gene-set membership (all / HVG / SVG / marker)
                       source: baseline_figs/scripts/pcc_all.csv Model rows (each model on its own scale; STFlow on
                       panel CP10k; Hist2ST retrained, log CP10k)
  fig4_maps_E3.csv     per spot of section E3 (held-out patient E): truth + prediction for ERBB2 and DPM2,
                       8 models (common_truth/erbb2_loader.py) + ridge on UNI (local, ln CPM)
  fig4_auroc.csv       per model x annotated section: AUROC of an epithelial score for tumour vs non-tumour spots
                       score = mean within-section z-score of KRT8, CLDN3, CLDN4, ERBB2, GRB7, MUC1, S100A14;
                       tumour = invasive cancer + cancer in situ, 'undetermined' excluded (as patient_reasons.py)
Run: python3 build_fig4_data.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
SCI = Path('/Users/yifei/Documents/science')
R = SCI / 'results_4_models'
sys.path.insert(0, str(R / 'common_truth'))
sys.path.insert(0, str(SCI / 'st_benching'))
import erbb2_loader as L                                    # noqa: E402
from ridge import data as rdata                             # noqa: E402

MODELS = ["HisToGene", "Hist2ST", "ST-Net", "DeepPT", "BLEEP", "TRIPLEX", "Path2Space", "STFlow"]
ANN = {'A': 'A1', 'B': 'B1', 'C': 'C1', 'D': 'D1', 'E': 'E1', 'F': 'F1', 'G': 'G2', 'H': 'H1'}
EPI = ['KRT8', 'CLDN3', 'CLDN4', 'ERBB2', 'GRB7', 'MUC1', 'S100A14']
RIDGE = R / 'ridge' / 'ridge_uni_hest112_local_cpm_panel_ln'


def gene_sets():
    a = pd.read_csv(R / 'baseline_figs/scripts/pcc_all.csv')
    m = a[a.comparator == 'Model'].groupby(['model', 'gene']).pcc.mean().reset_index()
    gs = pd.read_csv(SCI / 'results/gene_sets/gene_set_membership.csv')
    return m.merge(gs, on='gene', how='left')


def model_section(model, section, gene):
    """truth, pred and spot ids for one model, one section, one gene (aligned by array position)."""
    t, p = L.load(model, section[0], gene)[section]
    sid = np.array([rdata.norm_spot_id(s) for s in L.load_ids(model, section)])
    return pd.DataFrame({'spot_id': sid, 'truth': np.asarray(t, float), 'pred': np.asarray(p, float)})


def ridge_section(section, gene):
    z = np.load(RIDGE / f'fold_{section[0]}' / 'preds' / f'{section}.npz', allow_pickle=True)
    j = list(z['genes'].astype(str)).index(gene)
    sid = np.array([rdata.norm_spot_id(s) for s in z['spot_id']])
    return pd.DataFrame({'spot_id': sid, 'truth': z['truth'][:, j].astype(float), 'pred': z['pred'][:, j].astype(float)})


def maps(section='E3'):
    rows = []
    for gene in ['ERBB2', 'DPM2']:
        for m in MODELS:
            rows.append(model_section(m, section, gene).assign(model=m, gene=gene))
        rows.append(ridge_section(section, gene).assign(model='Ridge (UNI)', gene=gene))
    d = pd.concat(rows)
    xy = d.spot_id.str.split('x', expand=True).astype(int)
    d['gx'], d['gy'] = xy[0], xy[1]
    n = d.groupby(['gene', 'model']).size().unstack(0)
    assert n.nunique().max() == 1, f'spot counts differ between models:\n{n}'
    return d


def labels(section):
    df = pd.read_csv(SCI / f'her2st/data/ST-pat/lbl/{section}_labeled_coordinates.tsv', sep='\t').dropna(
        subset=['x', 'y', 'label'])
    lab = {f'{int(round(x))}x{int(round(y))}': str(l) for x, y, l in zip(df.x, df.y, df.label)}
    return lab


def zscore(v):
    s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0


def auroc():
    rows = []
    for P, sec in ANN.items():
        lab = labels(sec)
        src = {m: (lambda g, m=m: model_section(m, sec, g)) for m in MODELS}
        src['Ridge (UNI)'] = lambda g: ridge_section(sec, g)
        meas = None
        for who, fn in src.items():
            parts = []
            for g in EPI:
                d = fn(g)
                d = d[d.spot_id.map(lambda s: lab.get(s, 'undetermined')) != 'undetermined']
                parts.append(d.set_index('spot_id')[['truth', 'pred']].rename(columns=lambda c: f'{c}_{g}'))
            X = pd.concat(parts, axis=1, join='inner')
            y = X.index.map(lambda s: lab[s] in ('invasive cancer', 'cancer in situ')).values.astype(int)
            score = np.mean([zscore(X[f'pred_{g}']) for g in EPI], axis=0)
            rows.append(dict(model=who, patient=P, section=sec, n_spots=len(y), n_tumour=int(y.sum()),
                             auroc=roc_auc_score(y, score) if 0 < y.sum() < len(y) else np.nan))
            if who == 'Path2Space':                        # measured expression: log1p raw counts (common truth)
                ms = np.mean([zscore(X[f'truth_{g}']) for g in EPI], axis=0)
                meas = dict(model='Measured', patient=P, section=sec, n_spots=len(y), n_tumour=int(y.sum()),
                            auroc=roc_auc_score(y, ms) if 0 < y.sum() < len(y) else np.nan)
        rows.append(meas)
    return pd.DataFrame(rows)


def main():
    g = gene_sets(); g.to_csv(HERE / 'fig4_gene_sets.csv', index=False)
    print('gene sets:', g.groupby('model').size().to_dict())
    m = maps(); m.to_csv(HERE / 'fig4_maps_E3.csv', index=False)
    print('maps, PCC on E3:\n', m.groupby(['gene', 'model']).apply(lambda d: np.corrcoef(d.truth, d.pred)[0, 1])
          .unstack(0).round(3))
    a = auroc(); a.to_csv(HERE / 'fig4_auroc.csv', index=False)
    print('AUROC median:\n', a.groupby('model').auroc.median().round(3))


if __name__ == '__main__':
    main()
