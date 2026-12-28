#!/usr/bin/env python3
"""Paper 5 figures from n4_v2_thresholds.json and n4_v4_selective.json.

Fig1: per-condition operating point (fixed t95 -> MAT), FPR x, TPR y, 3 backbones.
Fig2: per-condition delta_norm vs iqr_ratio (symlog x, log y), coloured by lighting group.
Fig3: (a) lambda knob: FPR / TPR vs lambda; (b) trigger curve: FPR / TPR vs conditions anchored.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
T = json.loads((HERE / "n4_v2_thresholds.json").read_text())
S = json.loads((HERE / "n4_v4_selective.json").read_text())
OUT = HERE / "figures_paper5"
OUT.mkdir(exist_ok=True)
BBS = [("wrn50", "wide ResNet-50-2"), ("resnet18", "ResNet-18"), ("dinov2", "DINOv2 ViT-S/14")]
GRP = {"shift": ("#d62728", "shift_*"), "overexposed": ("#1f77b4", "overexposed"), "underexposed": ("#2ca02c", "underexposed")}
BBCOL = {"wrn50": "#1f77b4", "resnet18": "#ff7f0e", "dinov2": "#2ca02c"}

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---- Fig 1: per-condition operating points (fixed -> MAT)
fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.0), sharex=True, sharey=True)
for ax, (bb, name) in zip(axes, BBS):
    rows = T[bb]["rows"]
    for g, (col, lab) in GRP.items():
        rr = [r for r in rows if r["grp"] == g]
        x0 = [r["fpr"] for r in rr]; y0 = [r["tpr"] for r in rr]
        x1 = [r["fpr_mat"] for r in rr]; y1 = [r["tpr_mat"] for r in rr]
        ax.scatter(x0, y0, s=15, facecolor="none", edgecolor=col, linewidth=0.9, label=lab, zorder=3)
        ax.scatter(x1, y1, s=15, color=col, marker="D", linewidth=0, zorder=4)
        for a, b, c, d in zip(x0, y0, x1, y1):
            ax.annotate("", xy=(c, d), xytext=(a, b),
                        arrowprops=dict(arrowstyle="-|>", lw=0.5, color=col, alpha=0.5, shrinkA=0, shrinkB=0))
    ax.set_title(name)
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(alpha=0.18, lw=0.4)
axes[0].set_ylabel("TPR (bad flagged)")
for ax in axes: ax.set_xlabel("FPR (good flagged)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.6)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(OUT / "Fig1_operating_points.pdf"); fig.savefig(OUT / "Fig1_operating_points.png", dpi=180); plt.close(fig)

# ---- Fig 2: shape vs location of the condition-level good-score distribution
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), sharex=True, sharey=True)
for ax, (bb, name) in zip(axes, BBS):
    rows = T[bb]["rows"]
    for g, (col, lab) in GRP.items():
        rr = [r for r in rows if r["grp"] == g and r.get("iqr_ratio") is not None]
        ax.scatter([max(r["delta_norm"], -2.0) for r in rr], [r["iqr_ratio"] for r in rr],
                   s=15, color=col, alpha=0.85, label=lab, linewidth=0)
    ax.set_xscale("symlog", linthresh=0.05)
    ax.set_yscale("log")
    ax.axhline(1.0, lw=0.6, color="0.4")
    ax.axhspan(0.75, 1.25, color="0.9", zorder=-1)
    ax.set_title(name)
    ax.set_xlim(-2.0, 20.0); ax.set_ylim(0.2, 4.2)
    ax.set_xticks([-1, 0, 1, 10]); ax.set_xticklabels(["-1", "0", "1", "10"])
    ax.set_yticks([0.25, 0.5, 1, 2, 4]); ax.set_yticklabels(["0.25", "0.5", "1", "2", "4"])
    ax.minorticks_off()
axes[0].set_ylabel("iqr ratio (condition / regular)")
for ax in axes: ax.tick_params(labelbottom=True)
axes[1].set_xlabel("normalised shift  delta/median(regular)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.6)
fig.tight_layout(rect=(0, 0.085, 1, 1))
fig.savefig(OUT / "Fig2_shape_shift.pdf"); fig.savefig(OUT / "Fig2_shape_shift.png", dpi=180); plt.close(fig)

# ---- Fig 3: threshold-only repair families (lambda knob and label-free trigger)
LAMS = [0.0, 0.25, 0.5, 0.75, 1.0]
LAMKEYS = ["fpr", "fpr_l0.25", "fpr_l0.5", "fpr_l0.75", "fpr_mat"]
LAMKEYS_T = ["tpr", "tpr_l0.25", "tpr_l0.5", "tpr_l0.75", "tpr_mat"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.9))
for bb, _ in BBS:
    o = T[bb]["overall"]
    ax1.plot(LAMS, [o[k]["mean"] for k in LAMKEYS], "-o", color=BBCOL[bb], lw=1.3, ms=3.5)
    ax1.plot(LAMS, [o[k]["mean"] for k in LAMKEYS_T], "--s", color=BBCOL[bb], lw=1.3, ms=3.2, mfc="none")
ax1.set_xlim(-0.04, 1.04); ax1.set_ylim(0.0, 0.72)
ax1.set_xticks(LAMS); ax1.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
ax1.set_xlabel(r"$\lambda$ in  $t_{95} + \lambda\,\delta(c)$   (0 = fixed, 1 = MAT)")
ax1.set_ylabel("mean FPR / TPR over 39 conditions")
ax1.set_title("(a) Shrinkage knob")
ax1.grid(alpha=0.18, lw=0.4)

VKEY = {"wrn50": "wrn50", "resnet18": "rn18", "dinov2": "dinov2"}
for bb, _ in BBS:
    sw = sorted(S[VKEY[bb]]["summary"]["sweep"]["u25"], key=lambda r: r["n_anchor"])
    x = [r["n_anchor"] for r in sw]
    ax2.plot(x, [r["fpr"] for r in sw], "-", color=BBCOL[bb], lw=1.3)
    ax2.plot(x, [r["tpr"] for r in sw], "--", color=BBCOL[bb], lw=1.3)
    for n in (0, 10, 20, 39):
        r = next(q for q in sw if q["n_anchor"] == n)
        ax2.plot([n], [r["fpr"]], "o", color=BBCOL[bb], ms=3.5)
        ax2.plot([n], [r["tpr"]], "o", color=BBCOL[bb], ms=3.5, mfc="none")
ax2.set_xlim(-1, 40); ax2.set_ylim(0.0, 0.72)
ax2.set_xticks([0, 10, 20, 30, 39])
ax2.set_xlabel("conditions anchored (out of 39)")
ax2.set_title("(b) Label-free trigger (u25)")
ax2.grid(alpha=0.18, lw=0.4)

mh = [Line2D([0], [0], color="0.3", lw=1.3, ls="-", label="FPR"),
      Line2D([0], [0], color="0.3", lw=1.3, ls="--", label="TPR")]
for ax in (ax1, ax2):
    lg = ax.legend(handles=mh, loc="upper right", frameon=False, handlelength=1.6, fontsize=7.5)
    ax.add_artist(lg)
bh = [Line2D([0], [0], color=BBCOL[bb], lw=1.4, label=name) for bb, name in BBS]
fig.legend(handles=bh, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), columnspacing=1.6)
fig.tight_layout(rect=(0, 0.085, 1, 1))
fig.savefig(OUT / "Fig3_lambda_trigger.pdf"); fig.savefig(OUT / "Fig3_lambda_trigger.png", dpi=180); plt.close(fig)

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
print("figures 1-3 + tables written")
