# -*- coding: utf-8 -*-
"""N4 v2 threshold-family & exposure-group analysis (CPU, from saved per-image scores).

Inputs: <dir>/v2_shift.json + v2_scores_*.npz (wrn50)
        <dir>/v2_rn18_shift.json + v2_rn18_scores_*.npz (resnet18)
        <dir>/v2_dinov2_shift.json + v2_dinov2_scores_*.npz (dinov2, if present)
Output: <dir>/n4_v2_thresholds.json

Thresholds per shifted condition (regular-good anchor):
  fixed  : t = t95 (95th pct of regular good)
  MAT    : t = t95 + delta, delta = med(g_c) - med(g_reg)
  shrink : t = t95 + lam * delta, lam in {0.25,0.5,0.75,1.0}, and lam = n_c/(n_c+K), K in {10,20,40}
  quant  : t = 95th pct of the condition's own good scores (oracle re-estimation, uses g_c)
"""
import json, os
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent.parent / 'N4_MVTecAD2_pilot_2026-12-16'
BACKBONES = [('wrn50', 'v2_shift.json', 'v2_scores_%s.npz'),
             ('resnet18', 'v2_rn18_shift.json', 'v2_rn18_scores_%s.npz'),
             ('dinov2', 'v2_dinov2_shift.json', 'v2_dinov2_scores_%s.npz')]


def exposure_group(c):
    if c in ('overexposed', 'underexposed'):
        return c
    if c.startswith('shift_'):
        return 'shift'
    return 'other'


def eval_backbone(name, jf, npzf):
    r = json.load(open(D / jf))
    rows = []
    for sc in sorted(r):
        z = np.load(D / (npzf % sc), allow_pickle=True)
        score = z['score'].astype(np.float64); y = z['y'].astype(int); cond = z['cond'].astype(str)
        g_reg = score[(cond == 'regular') & (y == 0)]
        t95 = np.percentile(g_reg, 95); m0 = np.median(g_reg)
        iqr0 = np.percentile(g_reg, 75) - np.percentile(g_reg, 25)
        n_reg = len(g_reg)
        for c in sorted(set(cond)):
            if c == 'regular':
                continue
            g = score[(cond == c) & (y == 0)]; b = score[(cond == c) & (y == 1)]
            n_c = len(g)
            delta = np.median(g) - m0
            row = dict(scene=sc, cond=c, grp=exposure_group(c), n_good=int(n_c), n_bad=int(len(b)),
                       delta=float(delta), delta_norm=float(delta / iqr0) if iqr0 > 0 else None,
                       iqr_ratio=float((np.percentile(g, 75) - np.percentile(g, 25)) / iqr0) if iqr0 > 0 else None,
                       fpr=float((g > t95).mean()), tpr=float((b > t95).mean()),
                       fpr_mat=float((g > t95 + delta).mean()), tpr_mat=float((b > t95 + delta).mean()))
            for lam in (0.25, 0.5, 0.75):
                row[f'fpr_l{lam}'] = float((g > t95 + lam * delta).mean())
                row[f'tpr_l{lam}'] = float((b > t95 + lam * delta).mean())
            for K in (10, 20, 40):
                lam = n_c / (n_c + K)
                row[f'fpr_k{K}'] = float((g > t95 + lam * delta).mean())
                row[f'tpr_k{K}'] = float((b > t95 + lam * delta).mean())
            tq = np.percentile(g, 95)
            row['fpr_q'] = float((g > tq).mean()); row['tpr_q'] = float((b > tq).mean())
            rows.append(row)

    def agg(sel, keys):
        out = {}
        for k in keys:
            v = np.array([x[k] for x in sel if x.get(k) is not None], float)
            out[k] = dict(mean=round(float(v.mean()), 3), med=round(float(np.median(v)), 3)) if len(v) else None
        return out

    keys_thr = ['fpr', 'tpr', 'fpr_l0.25', 'tpr_l0.25', 'fpr_l0.5', 'tpr_l0.5', 'fpr_l0.75', 'tpr_l0.75',
                'fpr_mat', 'tpr_mat', 'fpr_k10', 'tpr_k10', 'fpr_k20', 'tpr_k20', 'fpr_k40', 'tpr_k40',
                'fpr_q', 'tpr_q']
    keys_diag = ['delta', 'delta_norm', 'iqr_ratio']
    out = dict(n_shifted=len(rows), overall=agg(rows, keys_thr + keys_diag), by_group={}, rows=rows)
    for grp in ('overexposed', 'underexposed', 'shift'):
        sel = [x for x in rows if x['grp'] == grp]
        out['by_group'][grp] = dict(n=len(sel), **agg(sel, keys_thr + keys_diag))
    # fractions of conditions with FPR>0.15 / >0.30
    fr = {}
    for k in ('fpr', 'fpr_l0.25', 'fpr_l0.5', 'fpr_l0.75', 'fpr_mat', 'fpr_k10', 'fpr_k20', 'fpr_k40', 'fpr_q'):
        v = np.array([x[k] for x in rows])
        fr[k] = dict(gt015=round(float((v > 0.15).mean()), 3), gt030=round(float((v > 0.30).mean()), 3))
    out['frac'] = fr
    return out


res = {}
for name, jf, npzf in BACKBONES:
    if (D / jf).exists():
        res[name] = eval_backbone(name, jf, npzf)
        print('OK', name, res[name]['n_shifted'])
    else:
        print('skip', name)
json.dump(res, open(D / 'n4_v2_thresholds.json', 'w'), indent=1, ensure_ascii=False)

# console summary
for name, v in res.items():
    print('\n==', name, 'n', v['n_shifted'])
    hdr = ['method', 'meanFPR', 'meanTPR', 'FPR>0.15', 'FPR>0.30']
    print('%-10s %8s %8s %9s %9s' % tuple(hdr))
    tmap = {'fixed': 'tpr', 'MAT': 'tpr_mat', 'shrink.5': 'tpr_l0.5', 'shrinkK20': 'tpr_k20', 'oracleQ': 'tpr_q'}
    for m, fk in [('fixed', 'fpr'), ('MAT', 'fpr_mat'), ('shrink.5', 'fpr_l0.5'), ('shrinkK20', 'fpr_k20'), ('oracleQ', 'fpr_q')]:
        tk = tmap[m]
        print('%-10s %8.3f %8.3f %9.3f %9.3f' % (m, v['overall'][fk]['mean'], v['overall'][tk]['mean'],
                                                  v['frac'][fk]['gt015'], v['frac'][fk]['gt030']))
    for g in ('overexposed', 'underexposed', 'shift'):
        gg = v['by_group'][g]
        print('  %-12s n=%2d fixed FPR %.3f TPR %.3f | shrinkK20 FPR %.3f TPR %.3f | MAT FPR %.3f TPR %.3f | d_norm %.3f iqr %.3f' % (
            g, gg['n'], gg['fpr']['mean'], gg['tpr']['mean'], gg['fpr_k20']['mean'], gg['tpr_k20']['mean'],
            gg['fpr_mat']['mean'], gg['tpr_mat']['mean'], gg['delta_norm']['med'], gg['iqr_ratio']['med']))
