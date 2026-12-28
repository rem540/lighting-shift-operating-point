#!/usr/bin/env python3
"""Bootstrap 95% CIs (B=1000, resampling the 39 non-regular conditions) for paper 5 tables.

Output: tables_paper5_ci.json with per-backbone CIs for
  - Table 1 fixed / MAT mean FPR and TPR
  - Table 3 by-group fixed / MAT mean FPR and TPR
  - Table 4 policy curves: fixed, trigger top-10, trigger top-20, MAT (u25 ranking from n4_v4_selective.json)
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[4] / "论文5—光照shift运行点—JEI" / "N4_MVTecAD2_pilot_2026-12-16"
T = json.loads((HERE / "n4_v2_thresholds.json").read_text())
V = json.loads((HERE / "n4_v4_selective.json").read_text())
KEYS = [("wrn50", "wrn50"), ("resnet18", "rn18"), ("dinov2", "dinov2")]
B = 1000
rng = np.random.default_rng(0)

def ci(vals, B=B):
    v = np.asarray(vals, float)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    m = v[idx].mean(1)
    return [round(float(v.mean()), 3), round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]

out = {"table1": {}, "table3": {}, "table4": {}}
for bb, vkey in KEYS:
    rows = T[bb]["rows"]
    n = len(rows)
    out["table1"][bb] = {
        "fixed_fpr": ci([r["fpr"] for r in rows]), "fixed_tpr": ci([r["tpr"] for r in rows]),
        "mat_fpr": ci([r["fpr_mat"] for r in rows]), "mat_tpr": ci([r["tpr_mat"] for r in rows]),
        "fixed_fpr_gt030_frac": ci([1.0 * (r["fpr"] > 0.30) for r in rows]),
        "mat_fpr_gt030_frac": ci([1.0 * (r["fpr_mat"] > 0.30) for r in rows]),
    }
    for g in ("shift", "overexposed", "underexposed"):
        rr = [r for r in rows if r["grp"] == g]
        out["table3"].setdefault(g, {})[bb] = {
            "n": len(rr),
            "fixed_fpr": ci([r["fpr"] for r in rr]), "fixed_tpr": ci([r["tpr"] for r in rr]),
            "mat_fpr": ci([r["fpr_mat"] for r in rr]), "mat_tpr": ci([r["tpr_mat"] for r in rr]),
        }
    # table 4: trigger policy.  Align rows by (scene, cond) with V[bb]['rows'] (u25).
    vr = {(r["scene"], r["cond"]): r for r in V[vkey]["rows"]}
    assert len(vr) == n
    u = np.array([vr[(r["scene"], r["cond"])]["u25"] for r in rows])
    order = np.argsort(-u)  # descending u25
    for name, k in (("fixed", 0), ("trig10", 10), ("trig20", 20), ("mat", n)):
        anchor = np.zeros(n, bool)
        anchor[order[:k]] = True
        fpr = np.array([r["fpr_mat"] if anchor[i] else r["fpr"] for i, r in enumerate(rows)])
        tpr = np.array([r["tpr_mat"] if anchor[i] else r["tpr"] for i, r in enumerate(rows)])
        out["table4"].setdefault(name, {})[bb] = {
            "n_anchor": int(k), "fpr": ci(fpr), "tpr": ci(tpr)}
out["meta"] = {"B": B, "unit": "condition (39 non-regular); trigger assignment fixed to observed top-k u25"}

(HERE / "tables_paper5_ci.json").write_text(json.dumps(out, indent=1))
for t in ("table1", "table3", "table4"):
    print("=====", t)
    for k, v in out[t].items():
        print(k, json.dumps(v, ensure_ascii=False))
