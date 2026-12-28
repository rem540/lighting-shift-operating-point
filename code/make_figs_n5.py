#!/usr/bin/env python3
"""Paper 5 figures from n4_v2_thresholds.json.
Fig1: per-condition operating point (fixed t95 -> MAT), FPR x, TPR y, 3 backbones.
Fig2: per-condition delta_norm vs iqr_ratio, coloured by lighting group, 3 backbones.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
T = json.loads((HERE / "n4_v2_thresholds.json").read_text())
OUT = HERE / "figures_paper5"
OUT.mkdir(exist_ok=True)
BBS = [("wrn50", "wideresnet-50-2"), ("resnet18", "ResNet-18"), ("dinov2", "DINOv2 ViT-S/14")]
GRP = {"shift": ("#d62728", "shift_*"), "overexposed": ("#1f77b4", "overexposed"), "underexposed": ("#2ca02c", "underexposed")}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---- Fig 1
fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.2), sharex=True, sharey=True)
for ax, (bb, name) in zip(axes, BBS):
    rows = T[bb]["rows"]
    for g, (col, lab) in GRP.items():
        rr = [r for r in rows if r["grp"] == g]
        x0 = [r["fpr"] for r in rr]; y0 = [r["tpr"] for r in rr]
        x1 = [r["fpr_mat"] for r in rr]; y1 = [r["tpr_mat"] for r in rr]
        ax.scatter(x0, y0, s=14, facecolor="none", edgecolor=col, linewidth=0.8, label=lab + " (fixed)")
        ax.scatter(x1, y1, s=14, color=col, marker="D", linewidth=0)
        for a, b, c, d in zip(x0, y0, x1, y1):
            ax.annotate("", xy=(c, d), xytext=(a, b), arrowprops=dict(arrowstyle="-|>", lw=0.5, color=col, alpha=0.6, shrinkA=0, shrinkB=0))
    ax.set_title(name)
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    ax.plot([0, 1], [0, 0], lw=0.4, color="0.6")
axes[0].set_ylabel("TPR (bad flagged)")
for ax in axes: ax.set_xlabel("FPR (good flagged)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.text(0.5, 0.955, "Conditions (39 non-regular): fixed t95 (open circles) -> MAT (filled diamonds)", ha="center", fontsize=9)
fig.tight_layout(rect=(0, 0.09, 1, 0.91))
fig.savefig(OUT / "Fig1_operating_points.pdf"); fig.savefig(OUT / "Fig1_operating_points.png", dpi=160); plt.close(fig)

# ---- Fig 2
fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.9), sharex=True, sharey=True)
for ax, (bb, name) in zip(axes, BBS):
    rows = T[bb]["rows"]
    for g, (col, lab) in GRP.items():
        rr = [r for r in rows if r["grp"] == g and r.get("iqr_ratio") is not None]
        ax.scatter([r["delta_norm"] for r in rr], [r["iqr_ratio"] for r in rr], s=14, color=col, alpha=0.8, label=lab, linewidth=0)
    ax.axhline(1.0, lw=0.6, color="0.4")
    ax.axhspan(0.75, 1.25, color="0.92", zorder=-1)
    ax.set_title(name)
    ax.set_xlim(-0.005, 0.16); ax.set_ylim(0.4, 1.8)
axes[0].set_ylabel("iqr ratio (condition / regular)")
for ax in axes: ax.set_xlabel("normalised shift  delta/median(regular)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.savefig(OUT / "Fig2_shape_shift.pdf"); fig.savefig(OUT / "Fig2_shape_shift.png", dpi=160); plt.close(fig)

# ---- Table JSON (for manuscript)
tab = {"table1_fixed_vs_mat": {}, "table2_threshold_family": {}, "table3_by_group": {}}
for bb, _ in BBS:
    o = T[bb]["overall"]; f = T[bb]["frac"]
    tab["table1_fixed_vs_mat"][bb] = {
        "fixed": [round(o["fpr"]["mean"], 3), round(o["tpr"]["mean"], 3), round(100 * f["fpr"]["gt015"], 1), round(100 * f["fpr"]["gt030"], 1)],
        "mat": [round(o["fpr_mat"]["mean"], 3), round(o["tpr_mat"]["mean"], 3), round(100 * f["fpr_mat"]["gt015"], 1), round(100 * f["fpr_mat"]["gt030"], 1)]}
    for name, kf, kt in [("fixed", "fpr", "tpr"), ("lam025", "fpr_l0.25", "tpr_l0.25"), ("lam05", "fpr_l0.5", "tpr_l0.5"),
                         ("lam075", "fpr_l0.75", "tpr_l0.75"), ("mat", "fpr_mat", "tpr_mat"), ("k10", "fpr_k10", "tpr_k10"),
                         ("k20", "fpr_k20", "tpr_k20"), ("k40", "fpr_k40", "tpr_k40"), ("oracle", "fpr_q", "tpr_q")]:
        tab["table2_threshold_family"].setdefault(name, {})[bb] = [round(o[kf]["mean"], 3), round(o[kt]["mean"], 3)]
    for gname in ("shift", "overexposed", "underexposed"):
        d = T[bb]["by_group"][gname]
        tab["table3_by_group"].setdefault(gname, {})[bb] = {"n": d["n"], "fixed": [round(d["fpr"]["mean"], 3), round(d["tpr"]["mean"], 3)],
                                                           "mat": [round(d["fpr_mat"]["mean"], 3), round(d["tpr_mat"]["mean"], 3)]}
(HERE / "tables_paper5.json").write_text(json.dumps(tab, indent=1))
print("figures + tables written")
