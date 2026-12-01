"""Training-size experiment figures (HER2ST, leave-one-patient-out, k = number of training patients).

Reads ../../tsize_summary/{fit_scores,by_k,paired_gap,paired_gap_by_k,k1_matrix}.csv (written by
st_benching/tsize/aggregate.py). Metric: per-gene PCC with the held-out patient's sections pooled,
mean over genes. Ridge alpha fixed to the k = 7 value of each test patient (alpha_mode "k7").

  1_pcc_vs_k        per test patient: TRIPLEX (each subset + mean) vs ridge on CIGAR features
                    (mean and min-max over every training subset of size k)
  2_gap_vs_k        paired gap TRIPLEX - ridge on the same training subset, local and full context
  3_ridge_saturation  every ridge config, PCC at k relative to k = 7, mean over the 8 test patients
  4_k1_matrix       ridge trained on one patient (rows), tested on another (cols)

Writes .svg (editable text), .pdf and .png next to this folder.   Run: python3 plot_tsize.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, "/Users/yifei/Documents/science/figures")
from paper_theme import FONT, GREY, INDIGO, INK, LAVENDER, MODEL_COLORS, MUTED, PINK, PURPLE  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SUM = os.path.join(HERE, "..", "..", "tsize_summary")
OUT = os.path.join(HERE, "..")
MODE = "k7"
KS = [1, 2, 4, 6, 7]
TESTS = ["B", "C", "A", "E"]                       # TRIPLEX test patients, easiest first
PAT_COLORS = {"B": PINK, "C": PURPLE, "A": INDIGO, "E": GREY}
TRIPLEX = MODEL_COLORS["TRIPLEX"]
RIDGE = {"ridge_cigar_local_cpm_panel_ln": ("Ridge, CIGAR local", "#7A7C8C"),
         "ridge_cigar_full_cpm_panel_ln": ("Ridge, CIGAR + global context", "#3A3C48")}

plt.rcParams.update({
    "font.family": FONT, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "svg.fonttype": "none", "pdf.fonttype": 42, "legend.frameon": False,
})

fits = pd.read_csv(f"{SUM}/fit_scores.csv")
byk = pd.read_csv(f"{SUM}/by_k.csv")
gap = pd.read_csv(f"{SUM}/paired_gap.csv")
k1 = pd.read_csv(f"{SUM}/k1_matrix.csv")
tri = fits[fits.model == "triplex"]
rid = fits[(fits.model != "triplex") & (fits.alpha_mode == MODE)]


def save(fig, name):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", name)


def fmt(v):
    """.20 / -.12 style; never '-.00'."""
    t = f"{v:.2f}".replace("0.", ".", 1)
    return ".00" if t == "-.00" else t


def kaxis(ax, ks=KS):
    ax.set_xticks(ks)
    ax.set_xlim(min(ks) - 0.4, max(ks) + 0.4)


# ---------------------------------------------------------------- 1  PCC vs k
ALL8 = ["B", "C", "D", "G", "H", "A", "E", "F"]   # by TRIPLEX k = 7 PCC, highest first
NOTE = ("Band: min–max over every ridge training subset of size k.   "
        "TRIPLEX dots: individual runs; k = 7 is the existing LOPO run.")


def pcc_panel(ax, P):
    for tag, (lab, col) in RIDGE.items():
        d = rid[(rid.model == tag) & (rid.test_patient == P)].groupby("k").pcc_mean
        m, lo, hi = d.mean(), d.min(), d.max()
        ax.fill_between(m.index, lo, hi, color=col, alpha=0.13, lw=0)
        ax.plot(m.index, m.values, color=col, lw=1.3, marker="o", ms=2.8, label=lab)
    t = tri[tri.test_patient == P]
    for k, g in t.groupby("k"):
        xs = np.full(len(g), k) + (np.linspace(-0.12, 0.12, len(g)) if len(g) > 1 else 0)
        ax.scatter(xs, g.pcc_mean, s=12, color=TRIPLEX, alpha=0.55, lw=0, zorder=3)
    tm = t.groupby("k").pcc_mean.mean()
    ax.plot(tm.index, tm.values, color=TRIPLEX, lw=1.6, marker="D", ms=3.5, zorder=4, label="TRIPLEX")
    ax.set_title(f"Test patient {P}", color=PAT_COLORS.get(P, INK), fontweight="bold")
    kaxis(ax)


def legend_and_note(fig, ax, bottom):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower left", bbox_to_anchor=(0.01, bottom * 0.3), ncol=3, handlelength=1.6)
    fig.text(0.02, 0.0, NOTE, ha="left", va="bottom", fontsize=8, color=MUTED)


# 1a  the 4 TRIPLEX test patients
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.7))
for ax, P in zip(axes, TESTS):
    pcc_panel(ax, P)
    ax.set_xlabel("Training patients (k)")
axes[0].set_ylabel("Mean gene PCC")
fig.tight_layout(w_pad=0.6, rect=(0, 0.17, 1, 1))
legend_and_note(fig, axes[0], 0.17)
save(fig, "1_pcc_vs_k")

# 1b  all 8 test patients (TRIPLEX k = 2 / 4 runs exist for B, C, A, E only)
fig, axes = plt.subplots(2, 4, figsize=(7.2, 5.0))
for ax, P in zip(axes.flat, ALL8):
    pcc_panel(ax, P)
for ax in axes[1]:
    ax.set_xlabel("Training patients (k)")
for ax in axes[:, 0]:
    ax.set_ylabel("Mean gene PCC")
fig.tight_layout(w_pad=0.6, h_pad=1.0, rect=(0, 0.09, 1, 1))
legend_and_note(fig, axes[0, 0], 0.09)
fig.text(0.98, 0.0, "TRIPLEX: k = 2 and 4 trained for B, C, A, E only", ha="right", va="bottom",
         fontsize=8, color=MUTED)
fig.texts[-2].set_text("Band: min–max over every ridge subset of size k.  TRIPLEX dots: individual runs.")
save(fig, "1b_pcc_vs_k_all_patients")

# 1c  patients pooled: each patient's mean over subsets, then the mean over patients
def pooled(ax, pats, title, delta=False):
    for tag, (lab, col) in RIDGE.items():
        per = rid[(rid.model == tag) & rid.test_patient.isin(pats)].groupby(["test_patient", "k"]).pcc_mean.mean()
        per = per.unstack("k")
        if delta:
            per = per.sub(per[7], axis=0)
        m = per.mean()
        se = per.std(ddof=1) / np.sqrt(len(per))
        ax.fill_between(m.index, m - se, m + se, color=col, alpha=0.15, lw=0)
        ax.plot(m.index, m.values, color=col, lw=1.4, marker="o", ms=3, label=lab)
    per = tri[tri.test_patient.isin(pats)].groupby(["test_patient", "k"]).pcc_mean.mean().unstack("k")
    per = per.dropna(axis=1, how="any")              # only k values every patient has
    if delta:
        per = per.sub(per[7], axis=0)
    m = per.mean()
    se = per.std(ddof=1) / np.sqrt(len(per))
    ax.errorbar(m.index, m.values, yerr=se.values, color=TRIPLEX, lw=1.7, marker="D", ms=4, capsize=2.5,
                elinewidth=0.9, zorder=4, label="TRIPLEX")
    ax.set_title(title)
    kaxis(ax)
    ax.set_xlabel("Training patients (k)")


fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
pooled(axes[0, 0], ALL8, "All 8 test patients")
pooled(axes[0, 1], TESTS, "The 4 patients with TRIPLEX at k = 2, 4")
pooled(axes[1, 0], ALL8, "All 8, change within each patient", delta=True)
pooled(axes[1, 1], TESTS, "4 TRIPLEX patients, change within each patient", delta=True)
axes[0, 0].set_ylabel("Mean gene PCC\n(mean of patients)")
axes[1, 0].set_ylabel("PCC − own k = 7 PCC\n(mean of patients)")
for ax in axes[1]:
    ax.axhline(0, color=GREY, lw=0.7, ls=":")
for ax in axes[0]:
    ax.set_xlabel("")
fig.tight_layout(w_pad=1.5, h_pad=1.2, rect=(0, 0.09, 1, 1))
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower left", bbox_to_anchor=(0.01, 0.03), ncol=3, handlelength=1.6)
fig.text(0.02, 0.0, "Each patient averaged over its training subsets first, so every patient counts once. "
         "Band / bars: ± 1 SE across patients.", ha="left", va="bottom", fontsize=8, color=MUTED)
save(fig, "1c_pcc_vs_k_pooled")

# ---------------------------------------------------------------- 2  paired gap vs k
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
g7 = gap[gap.alpha_mode == MODE]
for ax, (tag, (lab, _)) in zip(axes, RIDGE.items()):
    d = g7[(g7.ridge_model == tag) & g7.test_patient.isin(TESTS)]
    ax.axhline(0, color=GREY, lw=0.7, ls="--")
    for P in TESTS:
        dp = d[d.test_patient == P]
        off = (TESTS.index(P) - 1.5) * 0.12
        ax.scatter(dp.k + off, dp.gap, s=14, color=PAT_COLORS[P], lw=0, alpha=0.9,
                   label=f"Patient {P}", zorder=3)
        mp = dp.groupby("k").gap.mean()
        ax.plot(mp.index + off, mp.values, color=PAT_COLORS[P], lw=0.8, alpha=0.6)
    # mean over patients of each patient's mean (patients weighted equally)
    allm = d.groupby(["test_patient", "k"]).gap.mean().groupby("k").mean()
    ax.plot(allm.index, allm.values, color=INK, lw=2, marker="s", ms=4.5, zorder=4, label="Mean of patients")
    for k, v in allm.items():
        ax.annotate(f"{v:+.3f}", (k, v), xytext=(0, 7), textcoords="offset points", ha="center",
                    va="bottom", fontsize=8.5, color=INK, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=5)
    ax.set_title({"ridge_cigar_local_cpm_panel_ln": "TRIPLEX − ridge (CIGAR, local)",
                  "ridge_cigar_full_cpm_panel_ln": "TRIPLEX − ridge (CIGAR + global context)"}[tag])
    kaxis(ax, [2, 4, 7])
    ax.set_xlim(1.4, 7.9)
    ax.set_xlabel("Training patients (k)")
axes[0].set_ylabel("PCC gap, same training subset")
axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), handlelength=1.2)
fig.tight_layout()
save(fig, "2_gap_vs_k")

# ---------------------------------------------------------------- 3  ridge saturation
LABEL = {
    "ridge_uni_hest112_local_raw_ln": "UNI, raw ln",
    "ridge_uni_hest112_local_cpm_panel_ln": "UNI, CPM panel ln",
    "ridge_uni_hest112_local_cp10k_panel_log10": "UNI, CP10k panel log10",
    "ridge_uni_hest112_local_cp10k_full_log10": "UNI, CP10k full log10",
    "ridge_uni_hest112_local_mediannorm_panel_ln": "UNI, median-norm ln",
    "ridge_cigar_local_cpm_panel_ln": "CIGAR, CPM panel ln",
    "ridge_cigar_full_cpm_panel_ln": "CIGAR + global, CPM panel ln",
    "ridge_resnet50_local_cp10k_full_log10": "ResNet-50, CP10k full log10",
    "ridge_ctranspath_local_mediannorm_panel_ln": "CTransPath, median-norm ln",
}
COL = {"UNI": PURPLE, "CIGAR": PINK, "ResNet-50": GREY, "CTransPath": INDIGO}
b = byk[byk.alpha_mode == MODE]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
for tag, lab in LABEL.items():
    d = b[b.model == tag]
    m = d.groupby("k")["mean"].mean()                    # mean over 8 test patients
    r = m / m.loc[7]
    enc = lab.split(",")[0].replace(" + global", "")
    ls = "--" if "global" in lab else "-"
    alpha = 1.0 if tag in ("ridge_uni_hest112_local_cpm_panel_ln", "ridge_cigar_local_cpm_panel_ln",
                           "ridge_cigar_full_cpm_panel_ln", "ridge_resnet50_local_cp10k_full_log10",
                           "ridge_ctranspath_local_mediannorm_panel_ln") else 0.45
    axes[0].plot(m.index, m.values, color=COL[enc], ls=ls, lw=1.2, marker="o", ms=2.5, alpha=alpha, label=lab)
    axes[1].plot(r.index, r.values, color=COL[enc], ls=ls, lw=1.2, marker="o", ms=2.5, alpha=alpha)
axes[0].set_ylabel("Mean gene PCC (8 test patients)")
axes[1].set_ylabel("PCC relative to k = 7")
axes[1].axhline(1, color=GREY, lw=0.7, ls=":")
for ax in axes:
    kaxis(ax)
    ax.set_xlabel("Training patients (k)")
axes[0].set_title("Ridge, every configuration")
axes[1].set_title("Share of the k = 7 score reached")
axes[1].legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(1.02, 1.02),
               handlelength=1.8, fontsize=8)
fig.tight_layout()
save(fig, "3_ridge_saturation")

# ---------------------------------------------------------------- 4  k = 1 matrix
PATS = list("ABCDEFGH")
cmap = LinearSegmentedColormap.from_list("pp", ["#F7F6FB", LAVENDER, PURPLE, INDIGO])
SHOW = [("ridge_cigar_local_cpm_panel_ln", "Ridge, CIGAR local"),
        ("ridge_uni_hest112_local_cpm_panel_ln", "Ridge, UNI local")]
mats = []
for tag, _ in SHOW:
    d = k1[(k1.model == tag) & (k1.alpha_mode == MODE)]
    mats.append(d.pivot(index="train", columns="test", values="pcc").reindex(index=PATS, columns=PATS))
vmax = max(np.nanmax(m.values) for m in mats)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
for ax, M, (_, title) in zip(axes, mats, SHOW):
    im = ax.imshow(M.values, cmap=cmap, vmin=0, vmax=vmax)
    for i in range(8):
        for j in range(8):
            v = M.values[i, j]
            if np.isnan(v):
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="white", ec=GREY, lw=0.4, hatch="////"))
                continue
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=8,
                    color="white" if v > 0.55 * vmax else INK)
    ax.set_xticks(range(8), PATS)
    ax.set_yticks(range(8), PATS)
    ax.set_xlabel("Test patient")
    ax.set_ylabel("Training patient (k = 1)")
    ax.set_title(title)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    colm = np.nanmean(M.values, axis=0)
    for j, v in enumerate(colm):
        ax.text(j, 8.05, fmt(v), ha="center", va="center", fontsize=8,
                color=MUTED, style="italic")
    ax.text(-0.75, 8.05, "mean", ha="right", va="center", fontsize=8, color=MUTED, style="italic")
    ax.set_ylim(8.5, -0.5)
cb = fig.colorbar(im, ax=axes, shrink=0.7, pad=0.02)
cb.set_label("Mean gene PCC")
cb.outline.set_visible(False)
save(fig, "4_k1_matrix")


# ================================================================ key-message figures
LOCAL, FULL = "ridge_cigar_local_cpm_panel_ln", "ridge_cigar_full_cpm_panel_ln"


def per_patient(df, pats=None):
    """test patient x k table of the mean over training subsets."""
    if pats is not None:
        df = df[df.test_patient.isin(pats)]
    return df.groupby(["test_patient", "k"]).pcc_mean.mean().unstack("k")


# ---------------------------------------------------------------- 5  more patients help both models equally
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1, 1]))
ax = axes[0]
ax.axhline(0, color=GREY, lw=0.7, ls=":")
series = [(per_patient(rid[rid.model == LOCAL], TESTS), "Ridge, CIGAR local", "#7A7C8C", "o", -0.08),
          (per_patient(tri, TESTS)[[2, 4, 7]], "TRIPLEX", TRIPLEX, "D", 0.08)]
for per, lab, col, mk, off in series:
    d = per.sub(per[7], axis=0)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    ax.errorbar(m.index + off, m.values, yerr=se.values, color=col, lw=1.8, marker=mk, ms=4.5,
                capsize=2.5, elinewidth=0.9, label=lab, zorder=3)
    for k in (2, 4):
        ax.annotate(f"{m[k]:+.3f}", (k + off, m[k]), xytext=(-8 if off < 0 else 8, 0),
                    textcoords="offset points", ha="right" if off < 0 else "left", va="center",
                    fontsize=8.5, color=col, fontweight="bold")
kaxis(ax)
ax.set_xlabel("Training patients (k)")
ax.set_ylabel("PCC − same patient's k = 7 PCC")
ax.set_title("a  Gain from more training patients", loc="left")
ax.legend(loc="lower right", handlelength=1.6)
ax.text(0.97, 0.26, "Test patients B, C, A, E\nmean ± SE across patients", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=8, color=MUTED)

ax = axes[1]
b8 = byk[byk.alpha_mode == MODE]
for tag in LABEL:
    m = b8[b8.model == tag].groupby("k")["mean"].mean()
    ax.plot(m.index, m / m.loc[7], color=GREY, lw=0.8, alpha=0.6, zorder=1)
ax.plot([], [], color=GREY, lw=0.8, alpha=0.6, label="Ridge, 9 configs (8 patients)")
for per, lab, col, mk in [(per_patient(rid[rid.model == LOCAL], TESTS), "Ridge, CIGAR local", "#4A4C5A", "o"),
                          (per_patient(tri, TESTS)[[2, 4, 7]], "TRIPLEX", TRIPLEX, "D")]:
    m = per.mean()
    ax.plot(m.index, m / m.loc[7], color=col, lw=1.8, marker=mk, ms=4.5, label=lab + " (B, C, A, E)", zorder=3)
ax.axhspan(0.70, 0.80, xmin=0.12, xmax=0.27, color=PINK, alpha=0.15, lw=0, zorder=0)
ax.text(2.45, 0.735, "k = 2 reaches 70–80 %\nof the k = 7 score", fontsize=8.5,
        color=PINK, fontweight="bold", va="center")
ax.axhline(1, color=GREY, lw=0.7, ls=":")
kaxis(ax)
ax.set_ylim(0.5, 1.05)
ax.set_xlabel("Training patients (k)")
ax.set_ylabel("Mean PCC / mean PCC at k = 7")
ax.set_title("b  Share of the k = 7 score", loc="left")
ax.legend(loc="lower right", handlelength=1.6, fontsize=8)
fig.tight_layout(w_pad=2)
save(fig, "5_training_size_effect")

# ---------------------------------------------------------------- 6  who you train / test on matters more
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw=dict(width_ratios=[1.15, 1]))
ax = axes[0]
r1 = rid[(rid.model == LOCAL) & (rid.k == 1)]
r7 = per_patient(rid[rid.model == LOCAL])[7]
t7 = per_patient(tri)[7]
order = list(t7.sort_values(ascending=False).index)
BAD = {"E", "F"}
for i, P in enumerate(order):
    d = r1[r1.test_patient == P]
    for _, row in d.iterrows():
        donor = row.train_patients
        if donor == "E":
            ax.scatter(i + 0.13, row.pcc_mean, s=17, lw=0, color=PINK, zorder=2)
        elif donor == "F":
            ax.scatter(i + 0.13, row.pcc_mean, s=17, lw=1.1, facecolor="white", edgecolor=PINK, zorder=2)
        else:
            ax.scatter(i - 0.05, row.pcc_mean, s=13, lw=0, color=LAVENDER, zorder=2)
    ax.plot([i - 0.3, i + 0.3], [r7[P]] * 2, color=INK, lw=1.6, zorder=3)
    ax.scatter(i, t7[P], marker="D", s=26, color=TRIPLEX, zorder=4, ec="white", lw=0.5)
ax.axhline(0, color=GREY, lw=0.6, ls=":")
ax.set_xticks(range(len(order)), order)
ax.set_xlim(-0.6, len(order) - 0.4)
ax.set_xlabel("Test patient")
ax.set_ylabel("Mean gene PCC")
ax.set_title("a  Each test patient, each single training patient", loc="left")
h = [plt.Line2D([], [], ls="", marker="o", color=LAVENDER, ms=4, label="Ridge, trained on 1 patient"),
     plt.Line2D([], [], ls="", marker="o", color=PINK, ms=4, label="… trained on E"),
     plt.Line2D([], [], ls="", marker="o", mfc="white", mec=PINK, mew=1.1, ms=4, label="… trained on F"),
     plt.Line2D([], [], color=INK, lw=1.6, label="Ridge, k = 7"),
     plt.Line2D([], [], ls="", marker="D", color=TRIPLEX, ms=4.5, label="TRIPLEX, k = 7")]
ax.legend(handles=h, loc="upper right", fontsize=8, handlelength=1.2)

ax = axes[1]
rl = per_patient(rid[rid.model == LOCAL])
tr = per_patient(tri)
rk2 = rid[(rid.model == LOCAL) & (rid.k == 2)].groupby("test_patient").pcc_mean
rows = [  # label, ridge per-patient values (or one value), TRIPLEX value(s)
    ("How many training patients\n(PCC at k = 7 − at k = 2)", (rl[7] - rl[2]).values, (tr[7] - tr[2]).dropna().values),
    ("Which training patients\n(max − min over subsets, k = 2)", (rk2.max() - rk2.min()).values, None),
    ("Which test patient\n(max − min over patients, k = 7)", np.array([rl[7].max() - rl[7].min()]),
     np.array([tr[7].max() - tr[7].min()])),
]
for i, (lab, rv, tv) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.barh(y + 0.17, rv.mean(), height=0.32, color="#9A9CAD", alpha=0.55, lw=0)
    if len(rv) > 1:
        ax.scatter(rv, np.full(len(rv), y + 0.17), s=10, color="#4A4C5A", lw=0, zorder=3)
    ax.text(max(rv.max(), rv.mean()) + 0.012, y + 0.17, f"{rv.mean():.3f}", va="center", fontsize=8.5,
            color=INK, fontweight="bold")
    if tv is not None:
        ax.barh(y - 0.17, tv.mean(), height=0.32, color=TRIPLEX, alpha=0.45, lw=0)
        if len(tv) > 1:
            ax.scatter(tv, np.full(len(tv), y - 0.17), s=10, color=TRIPLEX, lw=0, zorder=3)
        ax.text(max(tv.max(), tv.mean()) + 0.012, y - 0.17, f"{tv.mean():.3f}", va="center", fontsize=8.5,
                color=TRIPLEX, fontweight="bold")
ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=8.5)
ax.set_xlabel("Change in mean gene PCC")
ax.set_xlim(0, 0.54)
ax.set_title("b  Size of each factor", loc="left")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#9A9CAD", alpha=0.55, label="Ridge, CIGAR local"),
                   plt.Rectangle((0, 0), 1, 1, color=TRIPLEX, alpha=0.45, label="TRIPLEX")],
          loc="upper right", fontsize=8)
ax.tick_params(axis="y", length=0)
fig.tight_layout(w_pad=1.5)
fig.text(0.99, -0.01, "Bars: mean over test patients; dots: individual test patients.",
         ha="right", va="top", fontsize=8, color=MUTED)
save(fig, "6_who_matters_more")
