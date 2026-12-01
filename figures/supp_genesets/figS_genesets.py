"""Supplementary figure - accuracy by gene set (old Fig 4c; moved out of new Fig 4 on 2026-11-24).

Per-gene PCC by gene set (all 833 genes, 41 HVGs, 20 SVGs, 5 HER2 markers), one small panel per model; stars:
two-sided Wilcoxon rank-sum vs the panel genes outside the set (v2; v1 compared with all genes). Drawn by gene_set_panel() in ../fig4_spatial/fig4.py, unchanged.
Run:  python3 figS_genesets.py [--pptx]
"""
import importlib.util
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('fig4', HERE.parent / 'fig4_spatial' / 'fig4.py')
f4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f4)                      # applies the shared +2 pt text bump once
fs = f4.fs

V = 'v2'   # v2 (2026-11-30): each set tested against the panel genes outside it


def draw():
    f4.nature_theme()
    gs = pd.read_csv(f4.OLD4 / 'fig4_gene_sets.csv')
    fig = fs.figure(180, 44)
    f4.gene_set_panel(fig, gs, 3, lambda y: fs.text(fig, 1.5, y + .35, 'Accuracy by gene set', size=fs.TITLE,
                                                     va='top', fontweight='bold'))
    return fig


def main():
    fs.save(draw(), HERE / f'figS_genesets_{V}')
    if '--pptx' in sys.argv:
        from mpl2pptx import save_pptx
        from paper_theme import apply_pptx_theme
        print('wrote', save_pptx(draw(), str(HERE / f'figS_genesets_{V}.pptx'), theme=apply_pptx_theme))


if __name__ == '__main__':
    main()
