"""New Fig 5 - The image encoder, not the architecture, sets accuracy (old Fig 3 v5, content unchanged).

Agreed figure order 2026-11-23 (see paper_figure_plan.md). This wrapper runs the old builder
(../fig3/fig3.py: data, layout, panels a-d) and writes the outputs here under the new number.
Run:  python3 fig5.py [--pptx]
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('old_fig3', HERE.parent / 'fig3' / 'fig3.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)                     # applies its own +2 pt text bump once
fs = old.fs

V = 'v1'


def main(pptx=False):
    arch, enc, gap, fits, tri = old.collect()
    fs.save(old.draw(arch, enc, gap, fits, tri), HERE / f'fig5_{V}')
    fs.write_source_data(old.source_tables(arch, enc, gap, fits, tri), HERE / f'fig5_{V}_source_data.xlsx')
    if pptx:
        from mpl2pptx import save_pptx
        from paper_theme import apply_pptx_theme
        print('wrote', save_pptx(old.draw(arch, enc, gap, fits, tri), str(HERE / f'fig5_{V}.pptx'),
                                 theme=apply_pptx_theme))


if __name__ == '__main__':
    main(pptx='--pptx' in sys.argv)
