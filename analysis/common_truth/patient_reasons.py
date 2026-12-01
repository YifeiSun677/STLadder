"""Why are some held-out patients (E, F) predicted so poorly? Two candidate explanations, per patient.

1. Spatial structure of the measured expression: Moran's I for every panel gene in every her2st section,
   on log1p(panel CPM) of the measured counts, 8-neighbour adjacency on the array grid (row-standardised).
   Spots = those scored in the benchmark (the held-out spots, as stored with the predictions).
   One value per gene per patient = mean over the patient's sections.     -> patient_moran.csv
2. Tumour content: pathologist annotation of the one labelled section per patient (ST-pat/lbl);
   tumour = invasive cancer + cancer in situ, share of the annotated spots (undetermined excluded).
                                                                          -> patient_tumour.csv
usage: python patient_reasons.py
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

SCI = Path("/Users/yifei/Documents/science")
H2 = SCI / "her2st" / "data"
CT = SCI / "results_4_models" / "common_truth"
PANEL = (SCI / "results" / "gene_sets" / "gene_set_all.txt").read_text().split()


def scored_spots() -> dict[str, list[str]]:
    out = {}
    for f in glob.glob(str(SCI / "ext_results" / "runs" / "ext_bleep" / "fold0*" / "preds" / "*.npz")):
        z = np.load(f, allow_pickle=True)
        if str(z["cohort"]) == "her2st":
            out[str(z["section"])] = [str(s) for s in z["spot_id"]]
    return out


def morans_i(x: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Moran's I per column of x (spots x genes); neighbours = the 8 surrounding array positions."""
    d = np.abs(xy[:, None, :] - xy[None, :, :]).max(-1)
    w = sparse.csr_matrix(((d == 1)).astype(float))
    rs = np.asarray(w.sum(1)).ravel()
    keep = rs > 0                                   # isolated spots carry no spatial information
    x, w = x[keep], w[keep][:, keep]
    w = sparse.diags(1 / np.asarray(w.sum(1)).ravel()) @ w
    z = x - x.mean(0)
    num = (z * (w @ z)).sum(0)
    den = (z ** 2).sum(0)
    return np.divide(len(z) / w.sum() * num, den, out=np.full(z.shape[1], np.nan), where=den > 0)


def main():
    rows = []
    for sec, ids in sorted(scored_spots().items()):
        f = H2 / "ST-cnts" / f"{sec}.tsv.gz"
        c = pd.read_csv(f, sep="\t", index_col=0).reindex(index=ids, columns=PANEL).fillna(0)
        lib = c.sum(1).replace(0, np.nan)
        x = np.log1p(c.div(lib, axis=0).fillna(0) * 1e6).to_numpy()
        xy = np.array([[float(v) for v in s.split("x")] for s in c.index])
        rows.append(pd.DataFrame(dict(patient=sec[0], section=sec, gene=PANEL, moran=morans_i(x, xy))))
    m = pd.concat(rows)
    m.groupby(["patient", "gene"]).moran.mean().reset_index().to_csv(CT / "patient_moran.csv", index=False,
                                                                       float_format="%.5f")
    print(m.groupby("patient").moran.median().round(3).to_string())

    t = []
    for f in sorted(glob.glob(str(H2 / "ST-pat" / "lbl" / "*_labeled_coordinates.tsv"))):
        sec = Path(f).name.split("_")[0]
        if sec[0] not in "ABCDEFGH":
            continue
        lab = pd.read_csv(f, sep="\t").label.dropna()
        lab = lab[lab != "undetermined"]
        tum = lab.isin(["invasive cancer", "cancer in situ"])
        t.append(dict(patient=sec[0], section=sec, n_annotated=len(lab), n_tumour=int(tum.sum()),
                      tumour_share=tum.mean()))
    t = pd.DataFrame(t)
    t.to_csv(CT / "patient_tumour.csv", index=False, float_format="%.4f")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
