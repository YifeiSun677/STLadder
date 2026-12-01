"""Fig 5 data: spatial structure (Moran's I of the measured expression) vs prediction accuracy, at gene, section
and patient level, for the 8 deep models (retrained Hist2ST) and the baselines.

  fig5_moran_section.csv  Moran's I per section x gene: log1p(panel CPM) of measured counts, 8-neighbour array
                          adjacency, row-standardised; the benchmark's scored spots (common_truth/patient_reasons.py,
                          the code behind patient_moran.csv; here kept per section instead of averaged)
  fig5_pcc_section.csv    per-gene PCC per section: 8 models (each on its own scale, STFlow on panel CP10k, as in
                          common_truth/erbb2_loader.py) and ridge on UNI (local, ln CPM)
  fig5_rho.csv            Spearman rho between Moran's I and PCC per predictor and level, with bootstrap 95% CIs
                          (gene: 833 genes; section: 36; patient: 8)
Run: python3 build_fig5_data.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
SCI = Path('/Users/yifei/Documents/science')
R = SCI / 'results_4_models'
sys.path.insert(0, str(R / 'common_truth')); sys.path.insert(0, str(SCI / 'st_benching'))
import erbb2_loader as L                                   # noqa: E402
import patient_reasons as PR                               # noqa: E402
from ridge.solver import gene_pcc                          # noqa: E402

MODELS = ["HisToGene", "Hist2ST", "ST-Net", "DeepPT", "BLEEP", "TRIPLEX", "Path2Space", "STFlow"]
PAT = list('ABCDEFGH')
RIDGE = R / 'ridge' / 'ridge_uni_hest112_local_cpm_panel_ln'


def moran_sections():
    rows = []
    for sec, ids in sorted(PR.scored_spots().items()):
        c = pd.read_csv(PR.H2 / 'ST-cnts' / f'{sec}.tsv.gz', sep='\t', index_col=0).reindex(index=ids, columns=PR.PANEL).fillna(0)
        lib = c.sum(1).replace(0, np.nan)
        x = np.log1p(c.div(lib, axis=0).fillna(0) * 1e6).to_numpy()
        xy = np.array([[float(v) for v in s.split('x')] for s in c.index])
        rows.append(pd.DataFrame(dict(patient=sec[0], section=sec, gene=PR.PANEL, moran=PR.morans_i(x, xy))))
    return pd.concat(rows)


def model_sections():
    """per-gene PCC per section for each model: the loader with every gene at once."""
    seen = {}

    def all_genes(genes, g='ERBB2'):
        seen['genes'] = [str(x) for x in np.asarray(genes).astype(str)]
        return slice(None)
    L._gi = all_genes
    deeppt_genes = [str(g) for g in np.load(R / 'stflow/stflow_lopo_833_normtarget_e20/fold00_A/preds/A1.npz')['genes']]
    rows = []
    for m in MODELS:
        for P in PAT:
            out = L.load(m, P)
            genes = deeppt_genes if m == 'DeepPT' else seen['genes']
            for sec, (t, p) in out.items():
                sec = sec if sec[0] == P else f'{P}{sec}'
                r = gene_pcc(np.asarray(p, float), np.asarray(t, float))
                rows.append(pd.DataFrame(dict(model=m, patient=P, section=sec, gene=genes, pcc=r)))
    for P in PAT:
        for f in sorted((RIDGE / f'fold_{P}' / 'preds').glob('*.npz')):
            z = np.load(f, allow_pickle=True)
            r = gene_pcc(z['pred'].astype(float), z['truth'].astype(float))
            rows.append(pd.DataFrame(dict(model='Ridge (UNI)', patient=P, section=f.stem,
                                          gene=[str(g) for g in z['genes']], pcc=r)))
    return pd.concat(rows)


def boot_rho(x, y, n=2000, seed=0):
    x, y = np.asarray(x), np.asarray(y)
    ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if np.unique(x[i]).size > 2:
            bs.append(spearmanr(x[i], y[i])[0])
    return spearmanr(x, y)[0], *np.nanpercentile(bs, [2.5, 97.5]), len(x)


def correlations(msec, psec):
    a = pd.read_csv(R / 'baseline_figs/scripts/pcc_all.csv'); b = pd.read_csv(R / 'baseline_figs/scripts/pcc_ann.csv')
    gene_m = msec.groupby('gene').moran.mean()
    pat_m = msec.groupby(['patient', 'gene']).moran.mean().groupby('patient').median()
    sec_m = msec.groupby('section').moran.median()
    # gene and patient level from the Fig 2 tables (sections pooled per patient); region mean on annotated sections
    pg = {m: a[(a.comparator == 'Model') & (a.model == m)] for m in MODELS}
    pg['Ridge (UNI)'] = a[(a.comparator == 'Ridge local') & (a.model == 'TRIPLEX')]      # UNI ridge, ln CPM
    pg['Region mean'] = b[(b.comparator == 'Region mean') & (b.model == 'TRIPLEX')]
    pg['Models (mean)'] = a[a.comparator == 'Model']
    rows = []
    for who, d in pg.items():
        g = d.groupby('gene').pcc.mean()
        j = pd.concat([gene_m, g], axis=1, join='inner')
        rows.append(dict(predictor=who, level='Gene', **dict(zip(['rho', 'lo', 'hi', 'n'], boot_rho(j.moran, j.pcc)))))
        p = d.groupby(['patient', 'gene']).pcc.mean().groupby('patient').median()
        rows.append(dict(predictor=who, level='Patient',
                         **dict(zip(['rho', 'lo', 'hi', 'n'], boot_rho(pat_m.loc[p.index], p)))))
    sp = {m: psec[psec.model == m] for m in MODELS + ['Ridge (UNI)']}
    sp['Models (mean)'] = psec[psec.model.isin(MODELS)]
    for who, d in sp.items():
        s = d.groupby(['section', 'gene']).pcc.mean().groupby('section').median()
        rows.append(dict(predictor=who, level='Section',
                         **dict(zip(['rho', 'lo', 'hi', 'n'], boot_rho(sec_m.loc[s.index], s)))))
    return pd.DataFrame(rows)


def main():
    msec = moran_sections(); msec.to_csv(HERE / 'fig5_moran_section.csv', index=False, float_format='%.5f')
    # check: averaging per patient reproduces patient_moran.csv
    old = pd.read_csv(R / 'common_truth/patient_moran.csv').set_index(['patient', 'gene']).moran
    new = msec.groupby(['patient', 'gene']).moran.mean()
    print("Moran's I per patient vs patient_moran.csv, max |diff|:", float((new - old.reindex(new.index)).abs().max()))
    psec = model_sections(); psec.to_csv(HERE / 'fig5_pcc_section.csv', index=False, float_format='%.5f')
    print('sections per model:', psec.groupby('model').section.nunique().to_dict())
    rho = correlations(msec, psec); rho.to_csv(HERE / 'fig5_rho.csv', index=False)
    print(rho.pivot(index='predictor', columns='level', values='rho').round(2))


if __name__ == '__main__':
    main()
