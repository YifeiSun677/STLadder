"""Fig 6 data: transfer to He et al. 2020 (other subtypes) and TCGA-BRCA (bulk), 8 models + ridge on UNI.

  fig6_subtype.csv   He et al. + her2st held-out: per model x subtype x gene, PCC = mean over that subtype's sections
                     of the per-section PCC of the 8-fold ensemble ('ens'); score_he.py gene filter (panel,
                     measured, truth SD > 0). her2st held-out uses the 8 folds' own held-out sections (fold 0-7)
  fig6_tcga_patient.csv  TCGA: per model x patient, Pearson r across the 833 panel genes between log1p(pseudo-bulk
                     panel CPM, frozen = TS + BS, mean of 8 folds) and log1p(bulk panel CPM); baseline = the same r
                     for the her2st average profile (all her2st spots' panel counts summed -> CPM), image-free
  fig6_tcga_genes.csv    TCGA: per model x stratum, share of genes whose across-patient Spearman r (score_tcga.py,
                     frozen) is > 0 -- a constant (image-free) prediction has r = 0
Run: python3 build_fig6_data.py
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

HERE = Path(__file__).resolve().parent
SCI = Path('/Users/yifei/Documents/science')
HE = SCI / 'ext_results/he_stnet/results/he_all'
TC = SCI / 'tcga_results/tcga'
META = SCI / 'tcga_upload/meta'
MODELS = ['histogene', 'hist2st', 'stnet', 'deeppt', 'bleep', 'triplex', 'path2space', 'stflow', 'ridge_uni']


def subtype():
    d = pd.read_csv(HE / 'per_gene_pcc.csv.gz', low_memory=False)
    d = d[d.model.isin(MODELS)]
    he = d[(d.cohort == 'he') & (d.fold == 'ens')]
    h2 = d[d.cohort == 'her2st']                                  # each fold's own held-out sections
    x = pd.concat([he, h2])
    return x.groupby(['model', 'subtype', 'gene']).pcc.mean().reset_index()


def tcga_patient():
    rna = pd.read_csv(META / 'rna/rna_panel_cpm.tsv', sep='\t', index_col=0)
    coh = pd.read_csv(META / 'cohort.csv', index_col=0)
    tot = None
    rows = []
    for m in MODELS:
        pb = pd.read_csv(TC / f'pseudobulk_{m}.tsv.gz', sep='\t', dtype={'fold': str})
        genes = [c for c in pb.columns if c not in ('model', 'fold', 'patient', 'cond', 'n_spots', 'n_windows')]
        if tot is None:
            for f in glob.glob(str(SCI / 'her2st/data/ST-cnts/*.tsv.gz')):
                c = pd.read_csv(f, sep='\t', index_col=0).reindex(columns=genes, fill_value=0).sum(0)
                tot = c if tot is None else tot + c
            base_prof = np.log1p((tot / tot.sum() * 1e6).values)
        p = pb[(pb.cond == 'frozen') & (pb.fold == 'mean')].set_index('patient')[genes]
        for pt in p.index.intersection(rna.index):
            b = np.log1p(rna.loc[pt, genes].values)
            rows.append(dict(model=m, patient=pt, stratum=coh.loc[pt, 'stratum'],
                             r=pearsonr(np.log1p(p.loc[pt].values), b)[0], r_base=pearsonr(base_prof, b)[0]))
    out = pd.DataFrame(rows)
    out['delta'] = out.r - out.r_base
    return out


def tcga_genes():
    rows = []
    for m in MODELS:
        g = pd.read_csv(TC / f'per_gene_{m}.tsv.gz', sep='\t')
        g = g[g.cond == 'frozen'].dropna(subset=['r'])
        for s, q in g.groupby('stratum'):
            rows.append(dict(model=m, stratum=s, n_genes=len(q), frac_pos=float((q.r > 0).mean()),
                             median_r=float(q.r.median())))
    return pd.DataFrame(rows)


def main():
    s = subtype(); s.to_csv(HERE / 'fig6_subtype.csv', index=False)
    print(s.groupby(['subtype', 'model']).pcc.median().unstack(0).round(3))
    p = tcga_patient(); p.to_csv(HERE / 'fig6_tcga_patient.csv', index=False)
    print(p.groupby('model').agg(r=('r', 'median'), above=('delta', lambda x: (x > 0).mean())).round(3))
    g = tcga_genes(); g.to_csv(HERE / 'fig6_tcga_genes.csv', index=False)
    print(g.pivot(index='model', columns='stratum', values='frac_pos').round(2))


if __name__ == '__main__':
    main()
