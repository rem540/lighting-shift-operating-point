#!/usr/bin/env python3
"""N4 v3 AU-PRO on test_public (MVTec AD 2 official metric), per lighting condition.

Input : v3_<bb>_test_public_<scene>.npz (score, maps 28x28, names, cond, y) + local masks
        <root>/<scene>/test_public/ground_truth/bad/<stem>_mask.png
Output: v3_aupro_<bb>.json  -> per-scene per-condition AU-PRO@FPR0.05 / @0.30 (+ aggregates)

Approximation note: anomaly maps are 28x28 (PatchCore-lite grid); they are bilinearly upsampled to
112x112, and masks are resized to the same 112x112 working grid.  FPR is computed over all non-defect
pixels of the condition's images (good images: every pixel; bad images: mask==0 pixels).  PRO(t) is the
mean, over all connected mask regions of that condition, of the fraction of region pixels above t.
AU-PRO@f is the area under PRO vs FPR up to FPR=f, divided by f (normalised as in MVTec AD eval).
"""
import os, re, json, argparse
import numpy as np
from PIL import Image

def load_mask_work(path, W):
    m = Image.open(path).convert("L").resize((W, W), Image.BILINEAR)
    return (np.asarray(m, np.float32) / 255.0) >= 0.5

def regions_of(mask):
    """4-connected components of a boolean mask -> list of (ys, xs)"""
    try:
        from scipy.ndimage import label
        lab, n = label(mask)
        return [(lab == k) for k in range(1, n + 1)]
    except Exception:
        return [mask]

def aupro(cond_items, thresholds):
    """cond_items: list of dict(map=28x28, mask=bool HxW | None). Returns (fpr, pro) arrays."""
    # background pixel sample + region pixel arrays
    rng = np.random.default_rng(0)
    bg = []
    regs = []
    for it in cond_items:
        m = np.asarray(Image.fromarray(it["map"].astype(np.float32)).resize((it["W"], it["W"]), Image.BILINEAR))
        if it["mask"] is None:
            bg.append(m.reshape(-1)[::7])
            continue
        mk = it["mask"]
        b = m[~mk]
        if b.size:
            bg.append(b.reshape(-1)[::7])
        for r in regions_of(mk):
            v = m[r]
            if v.size:
                if v.size > 4000:
                    v = v[rng.choice(v.size, 4000, replace=False)]
                regs.append(np.sort(v.astype(np.float32)))
    if not bg or not regs:
        return None, None
    bg = np.concatenate(bg).astype(np.float32)
    n_bg = bg.size
    fpr = np.empty(len(thresholds), np.float64)
    pro = np.empty(len(thresholds), np.float64)
    for i, t in enumerate(thresholds):
        fpr[i] = float((bg >= t).mean())
        pro[i] = float(np.mean([(r.size - np.searchsorted(r, t, side="left")) / r.size for r in regs]))
    o = np.argsort(fpr)
    return fpr[o], pro[o]

def area_upto(fpr, pro, fmax):
    """Normalised area under PRO(FPR) up to FPR=fmax (fpr sorted, starts >= 0)."""
    xs = [0.0]; ys = [pro[0] if len(pro) else 0.0]
    for f, p in zip(fpr, pro):
        if f <= fmax:
            xs.append(float(f)); ys.append(float(p))
        else:
            # interpolate the crossing
            if xs[-1] < fmax:
                f0, p0 = xs[-1], ys[-1]
                w = (fmax - f0) / (f - f0) if f > f0 else 0
                xs.append(fmax); ys.append(p0 + w * (p - p0))
            break
    if xs[-1] < fmax:
        xs.append(fmax); ys.append(ys[-1])
    _trap = getattr(np, "trapezoid", None) or np.trapz
    a = float(_trap(ys, xs)) / fmax
    return a

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"F:/WorkbuddyGZQ/论文/数据集/MVTec_AD_2/extracted/mvtec_ad_2")
    ap.add_argument("--v3dir", default=r"F:/WorkbuddyGZQ/论文/汇总与规划/03-下一批次/实验/N4_MVTecAD2_pilot_2026-12-16/v3")
    ap.add_argument("--bb", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--work", type=int, default=112)
    args = ap.parse_args()
    out_path = args.out or os.path.join(args.v3dir, "v3_aupro_%s.json" % args.bb)
    res = {}
    for sc in sorted(os.listdir(args.root)):
        f = os.path.join(args.v3dir, "v3_%s_test_public_%s.npz" % (args.bb, sc))
        if not os.path.isfile(f):
            continue
        z = np.load(f, allow_pickle=True)
        names = [str(x) for x in z["names"]]
        cond = [str(c) for c in z["cond"]]
        y = z["y"]
        maps = z["maps"]
        W = args.work
        # threshold grid: quantiles of all map pixel values of this scene + a top tail
        allv = maps.reshape(-1).astype(np.float32)
        qs = np.concatenate([np.linspace(0.50, 0.995, 120), np.linspace(0.995, 1.0, 40)[1:]])
        th = np.unique(np.quantile(allv, qs))
        res[sc] = {}
        for c in sorted(set(cond)):
            items = []
            for i, nm in enumerate(names):
                if cond[i] != c:
                    continue
                mm = None
                if y[i] == 1:
                    stem = nm[:-4]
                    mp = os.path.join(args.root, sc, "test_public", "ground_truth", "bad", stem + "_mask.png")
                    if os.path.isfile(mp):
                        mm = load_mask_work(mp, W)
                items.append(dict(map=maps[i].astype(np.float32), mask=mm, W=W))
            fpr, pro = aupro(items, th)
            if fpr is None:
                continue
            res[sc][c] = dict(n=len(items),
                              aupro05=round(area_upto(fpr, pro, 0.05), 4),
                              aupro30=round(area_upto(fpr, pro, 0.30), 4))
            print(sc, c, res[sc][c], flush=True)
    # aggregates over non-regular conditions
    agg = {}
    for g, pred in (("all_nonregular", lambda c: c != "regular"),
                    ("shift", lambda c: c.startswith("shift")),
                    ("overexposed", lambda c: c == "overexposed"),
                    ("underexposed", lambda c: c == "underexposed")):
        vals05, vals30 = [], []
        for sc in res:
            for c, v in res[sc].items():
                if pred(c):
                    vals05.append(v["aupro05"]); vals30.append(v["aupro30"])
        agg[g] = dict(n=len(vals05), aupro05=round(float(np.mean(vals05)), 4), aupro30=round(float(np.mean(vals30)), 4))
    res["_agg"] = agg
    json.dump(res, open(out_path, "w"), indent=1)
    print("AGG", json.dumps(agg))
    print("WROTE", out_path)

if __name__ == "__main__":
    main()
