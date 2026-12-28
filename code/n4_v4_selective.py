#!/usr/bin/env python3
"""N4 v4 (2026-12-28): label-free trigger for median anchoring (selective MAT).

Question: in deployment the lighting condition and the good/bad labels are unknown.  Can an unlabeled
statistic of the incoming batch decide when to anchor the threshold?
  u25(c) = q25(all scores of condition c) - q25(all scores of regular)
  u50(c) = median(all scores of c) - median(all scores of regular)
Binary policy: anchor (MAT) if u > tau else fixed t95.  Sweep tau over the 39 conditions.
Input: v2_*_scores_<scene>.npz (test_public, per-image score + y + cond), n=47 conditions, 39 non-regular.
"""
import json, argparse
from pathlib import Path
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parents[4] / "论文5—光照shift运行点—JEI" / "N4_MVTecAD2_pilot_2026-12-16"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    D = Path(args.dir)
    prefixes = {"wrn50": "v2_scores_", "rn18": "v2_rn18_scores_", "dinov2": "v2_dinov2_scores_"}
    out = {}
    for bb, pre in prefixes.items():
        rows = []
        for f in sorted(D.glob(pre + "*.npz")):
            sc = f.stem.replace(pre, "")
            z = np.load(f, allow_pickle=True)
            s, y, c = z["score"].astype(float), z["y"].astype(int), z["cond"].astype(str)
            reg = c == "regular"
            rg = s[reg & (y == 0)]
            t95 = float(np.percentile(rg, 95)); m0 = float(np.median(rg))
            r_all = s[reg]
            rq25 = float(np.percentile(r_all, 25)); rq50 = float(np.median(r_all))
            for cc in sorted(set(c)):
                if cc == "regular":
                    continue
                m = c == cc
                g = s[m & (y == 0)]; b = s[m & (y == 1)]; a = s[m]
                if len(g) == 0 or len(b) == 0:
                    continue
                delta = float(np.median(g)) - m0
                tmat = t95 + delta
                rows.append(dict(scene=sc, cond=cc,
                                 u25=float(np.percentile(a, 25)) - rq25,
                                 u50=float(np.median(a)) - rq50,
                                 delta=delta,
                                 fpr=float((g > t95).mean()), tpr=float((b > t95).mean()),
                                 fpr_mat=float((g > tmat).mean()), tpr_mat=float((b > tmat).mean())))
        n = len(rows)
        summ = dict(n=n,
                    fixed=[round(np.mean([r["fpr"] for r in rows]), 3), round(np.mean([r["tpr"] for r in rows]), 3)],
                    mat=[round(np.mean([r["fpr_mat"] for r in rows]), 3), round(np.mean([r["tpr_mat"] for r in rows]), 3)])
        # spearman between trigger statistic and delta
        def spearman(a, b):
            ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float)
            ra -= ra.mean(); rb -= rb.mean()
            return float((ra * rb).sum() / np.sqrt((ra * ra).sum() * (rb * rb).sum()))
        summ["spearman_u25_delta"] = round(spearman([r["u25"] for r in rows], [r["delta"] for r in rows]), 3)
        summ["spearman_u50_delta"] = round(spearman([r["u50"] for r in rows], [r["delta"] for r in rows]), 3)
        # sweep tau for u25 and u50
        sweep = {}
        for stat in ("u25", "u50"):
            pts = []
            vals = sorted(set(r[stat] for r in rows))
            cand = [vals[0] - 1e-9] + [(vals[i] + vals[i + 1]) / 2 for i in range(len(vals) - 1)] + [vals[-1] + 1e-9]
            for tau in cand:
                sel = [r for r in rows if r[stat] > tau]
                fpr = np.mean([(r["fpr_mat"] if r[stat] > tau else r["fpr"]) for r in rows])
                tpr = np.mean([(r["tpr_mat"] if r[stat] > tau else r["tpr"]) for r in rows])
                pts.append(dict(tau=float(tau), n_anchor=len(sel), fpr=round(float(fpr), 3), tpr=round(float(tpr), 3)))
            # keep a compact set: all points (39) fine
            sweep[stat] = pts
        summ["sweep"] = sweep
        out[bb] = dict(rows=rows, summary=summ)
        print("==", bb, json.dumps({k: v for k, v in summ.items() if k != "sweep"}))
        for stat in ("u25", "u50"):
            pts = sweep[stat]
            # print points where n_anchor in {0,5,10,...,39}
            sel = [pts[-1]] + [p for p in pts if p["n_anchor"] in (5, 10, 15, 20, 25, 30, 35)]
            print(" ", stat, [(p["n_anchor"], p["fpr"], p["tpr"]) for p in sel])
    outp = Path(args.out) if args.out else D / "n4_v4_selective.json"
    outp.write_text(json.dumps(out, indent=1))
    print("WROTE", outp)

if __name__ == "__main__":
    main()
