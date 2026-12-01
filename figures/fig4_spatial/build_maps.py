"""Fig 4a map data for section E1 (held-out patient E; the section the pathologist annotated).

Reuses ../fig4/build_fig4_data.py maps() unchanged (8 models via common_truth/erbb2_loader.py, ridge on UNI local
ln CPM). Writes fig4_maps_E1.csv here. Run: python3 build_maps.py
"""
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('b4', HERE.parent / 'fig4' / 'build_fig4_data.py')
b4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b4)

SECTION = 'E1'

if __name__ == '__main__':
    m = b4.maps(SECTION)
    m.to_csv(HERE / f'fig4_maps_{SECTION}.csv', index=False)
    print(f'maps, PCC on {SECTION}:\n', m.groupby(['gene', 'model']).apply(
        lambda d: np.corrcoef(d.truth, d.pred)[0, 1]).unstack(0).round(3))
    print('spots per map:', m.groupby(['gene', 'model']).size().unique())
