"""Region-mean baseline: which genes do (nearly) all 8 deep models beat / fail to beat,
are those groups enriched for the panel's HVG / SVG / marker sets, and does Moran's I track it?
Inputs: genes_won_by_baseline.csv (genes_won.py), common_truth/patient_moran.csv, gene_sets/*.
Moran's I = per-gene mean over the 8 patients (each patient = mean over its sections, all spots)."""
import sys, os
import numpy as np, pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr, kruskal
import statsmodels.api as sm

R = '/Users/yifei/Documents/science'
SLUG = sys.argv[1] if len(sys.argv) > 1 else 'region_mean'   # region_mean | ridge_local | ridge_context
BF = f'{R}/results_4_models/baseline_figs'; OUT = f'{BF}/{SLUG}_genes'; os.makedirs(OUT, exist_ok=True)
MODELS = ["ST-Net", "HisToGene", "Hist2ST", "DeepPT", "BLEEP", "TRIPLEX", "Path2Space", "STFlow"]

d = pd.read_csv(f'{BF}/genes_won_by_baseline.csv').query('baseline == @SLUG').copy()
d['n_lost'] = d.n_models_scored - d.n_models_won
mor = pd.read_csv(f'{R}/results_4_models/common_truth/patient_moran.csv')
d = d.merge(mor.groupby('gene').moran.mean().rename('moran').reset_index(), on='gene', how='left')
d = d.merge(pd.read_csv(f'{R}/results/gene_sets/modelgenevar_blocked.csv', usecols=['gene', 'mean'])
            .rename(columns={'mean': 'mean_logexpr'}), on='gene', how='left')
d['delta_pcc'] = d.mean_model_pcc - d.mean_baseline_pcc

def grp(r):
    if r.n_lost == 0: return 'win_all'
    if r.n_lost == 1: return 'win_7of8'
    if r.n_lost == 2: return 'win_6of8'
    if r.n_models_won == 0: return 'lose_all'
    if r.n_models_won == 1: return 'lose_7of8'
    if r.n_models_won == 2: return 'lose_6of8'
    return 'mixed'
d['group'] = d.apply(grp, axis=1)
ORDER = ['win_all', 'win_7of8', 'win_6of8', 'mixed', 'lose_6of8', 'lose_7of8', 'lose_all']

def lost_to(r):  # for near-all groups, name the odd model(s) out
    m = [x for x in MODELS if pd.notna(r[x]) and (r[x] is False or r[x] == 'False')] if r.group.startswith('win') else \
        [x for x in MODELS if pd.notna(r[x]) and (r[x] is True or r[x] == 'True')]
    return ';'.join(m)
d['odd_models'] = d.apply(lambda r: lost_to(r) if r.group in ORDER[1:3] + ORDER[4:6] else '', axis=1)
cols = ['gene', 'group', 'n_models_won', 'n_models_scored', 'odd_models', 'mean_model_pcc', 'mean_baseline_pcc',
        'delta_pcc', 'moran', 'mean_logexpr', 'hvg', 'svg', 'marker']
d[cols].sort_values(['group', 'delta_pcc'], key=lambda s: s.map({g: i for i, g in enumerate(ORDER)}) if s.name == 'group' else -s) \
    .to_csv(f'{OUT}/gene_groups.csv', index=False)

print(d.group.value_counts().reindex(ORDER).to_string(), '\n')
for g in ORDER:
    if g == 'mixed': continue
    s = d[d.group == g].sort_values('delta_pcc', ascending=g.startswith('lose'))
    print(f'## {g} ({len(s)}):'); print(', '.join(s.gene + np.where(s.odd_models != '', '[' + s.odd_models + ']', '')), '\n')

# ---- enrichment (Fisher, background = 833-gene panel) ----
sets = {'win_all': d.group == 'win_all', 'win_>=7': d.group.isin(ORDER[:2]), 'win_>=6': d.group.isin(ORDER[:3]),
        'lose_all': d.group == 'lose_all', 'lose_>=7': d.group.isin(ORDER[5:]), 'lose_>=6': d.group.isin(ORDER[4:])}
rows = []
for q, inq in sets.items():
    for gs in ['hvg', 'svg', 'marker']:
        ins = d[gs].astype(bool)
        t = [[(inq & ins).sum(), (inq & ~ins).sum()], [(~inq & ins).sum(), (~inq & ~ins).sum()]]
        orr, p = fisher_exact(t)
        rows.append(dict(query=q, gene_set=gs, n_query=inq.sum(), n_set=ins.sum(), overlap=t[0][0],
                         expected=round(inq.sum() * ins.sum() / len(d), 2), odds_ratio=orr, p=p,
                         genes=';'.join(d.gene[inq & ins])))
en = pd.DataFrame(rows)
from statsmodels.stats.multitest import multipletests
en['p_bh'] = multipletests(en.p, method='fdr_bh')[1]
en.to_csv(f'{OUT}/enrichment_panel_sets.csv', index=False)
print(en.drop(columns='genes').round(4).to_string(index=False), '\n')

# ---- Moran's I ----
print(d.groupby('group')[['moran', 'mean_logexpr', 'mean_baseline_pcc', 'mean_model_pcc']].median().reindex(ORDER).round(3).to_string())
print('Kruskal across 7 groups (Moran):', kruskal(*[d.moran[d.group == g] for g in ORDER]).pvalue)
for a, b in [('win_all', 'lose_all'), ('win_>=7', 'lose_>=7'), ('win_>=6', 'lose_>=6')]:
    x, y = d.moran[sets[a]], d.moran[sets[b]]
    u = mannwhitneyu(x, y); print(f'Moran {a} vs {b}: medians {x.median():.3f} vs {y.median():.3f}, '
                                  f'rank-biserial {1 - 2 * u.statistic / (len(x) * len(y)):+.2f}, p={u.pvalue:.2g}')
for v in ['n_models_won', 'delta_pcc', 'mean_model_pcc', 'mean_baseline_pcc', 'mean_logexpr']:
    r = spearmanr(d.moran, d[v]); print(f'Spearman Moran vs {v}: rho={r.statistic:+.3f} p={r.pvalue:.2g}')
# does Moran explain wins beyond expression level? binomial GLM on (won, lost) out of n_scored
X = pd.DataFrame({'moran_z': (d.moran - d.moran.mean()) / d.moran.std(),
                  'logexpr_z': (d.mean_logexpr - d.mean_logexpr.mean()) / d.mean_logexpr.std()})
for xs in [['moran_z'], ['moran_z', 'logexpr_z']]:
    m = sm.GLM(np.c_[d.n_models_won, d.n_lost], sm.add_constant(X[xs]), family=sm.families.Binomial()).fit()
    print('GLM', xs, ' OR per SD:', np.exp(m.params[1:]).round(3).to_dict(), ' p:', m.pvalues[1:].map('{:.2g}'.format).to_dict())
d.to_csv(f'{OUT}/_full.csv', index=False)
