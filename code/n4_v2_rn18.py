#!/usr/bin/env python3
"""N4 v2 (2026-12-26): PatchCore-lite scores per image + shape/position diagnostics.

同一 v1 特征与打分，但保存每张测试图分数，并计算：跨光照 good 分数分布的
iqr_ratio（形状是否保持）、位置平移 delta、固定阈值 t95 的 TPR/FPR、
median-anchored (MAT) 阈值 t95+delta 的 TPR/FPR、以及 AUROC。

- backbone: wide_resnet50_2 (ImageNet 预训练, 冻结)；特征: layer2(512) + layer3(1024) 上采样对齐→concat(1536)
- patch: 自适应池到 28×28 grid → 每图 784 个 patch（L2 归一化）
- 记忆库: 从 train+val(good) 的 patch 中随机采样 ≤30000 个
- 分数: 每个测试 patch → 到记忆库的最近邻余弦距离（1 - max dot）→ 每图取 top 5% patch 距离的均值
- 输出: 每场景每光照条件的 AUROC、good 中位分数、top-5% 阈值下 TPR/FPR；并给出「同 FPR=5%/10%」的 TPR
"""
import os, re, json, argparse, math
import numpy as np
import torch
import torchvision
import torchvision.transforms.functional as TF
from torchvision.models import wide_resnet50_2, Wide_ResNet50_2_Weights, resnet18, ResNet18_Weights

def list_cond(root, sc, sub):
    d = os.path.join(root, sc, sub); out = []
    for f in sorted(os.listdir(d)):
        if f.endswith('.png'):
            out.append((os.path.join(d, f), re.sub(r'^\d+_', '', f)[:-4]))
    return out

def auc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return float('nan')
    r = np.argsort(np.argsort(s)) + 1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/home/user/ZHAO/datasets/MVTec_AD_2/extracted/mvtec_ad_2')
    ap.add_argument('--out', default='/home/user/ZHAO/n4_pilot/v2_rn18_shift.json')
    ap.add_argument('--bank', type=int, default=30000)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--grid', type=int, default=28)
    args = ap.parse_args()
    dev = 'cuda:0'
    torch.manual_seed(0); rng = np.random.default_rng(0)

    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).to(dev).eval()
    feats = {}
    def hook(name):
        def f(mod, inp, out): feats[name] = out
        return f
    m.layer2.register_forward_hook(hook('l2'))
    m.layer3.register_forward_hook(hook('l3'))
    mean = torch.tensor([0.485,0.456,0.406]).view(1,3,1,1).to(dev)
    std = torch.tensor([0.229,0.224,0.225]).view(1,3,1,1).to(dev)

    @torch.no_grad()
    def patches(paths, bs=args.bs):
        """返回 (N, grid*grid, 1536) float32 numpy"""
        outs = []
        for i in range(0, len(paths), bs):
            ims = []
            for p in paths[i:i+bs]:
                im = torchvision.io.read_image(p).float() / 255.0
                if im.shape[0] == 1: im = im.repeat(3,1,1)
                elif im.shape[0] == 4: im = im[:3]
                ims.append(TF.resize(im, [448, 448], antialias=True))
            x = (torch.stack(ims).to(dev) - mean) / std
            # forward up to layer3 only via manual: use model.fit? simpler: call m(x) but stop early:
            x = m.conv1(x); x = m.bn1(x); x = m.relu(x); x = m.maxpool(x)
            x = m.layer1(x); x = m.layer2(x)   # sets feats
            x = m.layer3(x)
            f2 = feats['l2']; f3 = feats['l3']
            f3u = torch.nn.functional.interpolate(f3, size=f2.shape[-2:], mode='nearest')
            f = torch.cat([f2, f3u], 1)                      # (B,1536,H,W)
            f = torch.nn.functional.adaptive_avg_pool2d(f, args.grid)
            f = torch.nn.functional.normalize(f, dim=1)      # channel-wise L2? no: want per-patch L2
            f = f.flatten(2).transpose(1, 2)                 # (B, P, 1536)
            f = torch.nn.functional.normalize(f, dim=2)
            outs.append(f.cpu().numpy().astype(np.float32))
            feats.clear()
        return np.concatenate(outs, 0)

    out = {}
    for sc in sorted(d for d in os.listdir(args.root) if os.path.isdir(os.path.join(args.root, d))):
        tr = list_cond(args.root, sc, 'train/good') + list_cond(args.root, sc, 'validation/good')
        Ptr = patches([p for p, _ in tr])                      # (Ntr, P, D)
        flat = Ptr.reshape(-1, Ptr.shape[-1])
        if flat.shape[0] > args.bank:
            sel = rng.choice(flat.shape[0], args.bank, replace=False)
            bank = flat[sel]
        else:
            bank = flat
        tests = [(p, c, 0) for p, c in list_cond(args.root, sc, 'test_public/good')] + \
                [(p, c, 1) for p, c in list_cond(args.root, sc, 'test_public/bad')]
        Pte = patches([t[0] for t in tests])                    # (Nte, P, D)
        Nte, P, D = Pte.shape
        q = Pte.reshape(-1, D)
        # 最近邻余弦距离 → 分块算
        mind = np.empty(q.shape[0], np.float32)
        CH = 4000
        B = bank.T                                               # (D, Nb)
        for i in range(0, q.shape[0], CH):
            dots = q[i:i+CH] @ B
            mind[i:i+CH] = 1.0 - dots.max(1)
        mind = mind.reshape(Nte, P)
        k = max(1, int(round(0.05 * P)))
        score = np.sort(mind, 1)[:, -k:].mean(1)

        y = np.array([t[2] for t in tests]); cnd = np.array([t[1] for t in tests])
        res = {'n_train': len(tr), 'n_test': len(tests), 'bank': int(bank.shape[0]), 'k': k, 'conds': {}}
        conds = sorted(set(cnd))
        for c in conds:
            mm = cnd == c
            res['conds'][c] = dict(n_good=int((y[mm]==0).sum()), n_bad=int((y[mm]==1).sum()),
                                   auroc=round(auc(y[mm], score[mm]), 3),
                                   good_med=round(float(np.median(score[mm][y[mm]==0])), 4),
                                   bad_med=round(float(np.median(score[mm][y[mm]==1])), 4))
        # 阈值：regular-good 的 95 分位（t95）
        reg_good = score[(cnd == 'regular') & (y == 0)]
        t95 = float(np.percentile(reg_good, 95)) if len(reg_good) else float(np.percentile(score[y==0], 95))
        res['t95'] = round(t95, 4)
        g_reg = score[(cnd == 'regular') & (y == 0)]
        m0 = float(np.median(g_reg)); iqr0 = float(np.percentile(g_reg, 75) - np.percentile(g_reg, 25))
        res['clean_med'] = round(m0, 4); res['clean_iqr'] = round(iqr0, 4)
        for c in conds:
            cc = res['conds'][c]; mm = cnd == c
            g = score[mm][y[mm] == 0]; b = score[mm][y[mm] == 1]
            cmed = float(np.median(g)); ciqr = float(np.percentile(g, 75) - np.percentile(g, 25)) if len(g) > 1 else float('nan')
            delta = cmed - m0
            t_mat = t95 + delta
            cc['tpr'] = round(float((b > t95).mean()), 3)
            cc['fpr'] = round(float((g > t95).mean()), 3)
            cc['med'] = round(cmed, 4)
            cc['delta'] = round(delta, 4)
            cc['iqr_ratio'] = round(ciqr / iqr0, 3) if iqr0 > 0 and ciqr == ciqr else None
            cc['tpr_mat'] = round(float((b > t_mat).mean()), 3)
            cc['fpr_mat'] = round(float((g > t_mat).mean()), 3)
        # per-image scores for downstream analysis
        np.savez(os.path.join(os.path.dirname(args.out), f'v2_rn18_scores_{sc}.npz'),
                 score=score.astype(np.float32), y=y.astype(np.int8), cond=cnd)
        out[sc] = res
        print(sc, json.dumps(res['conds']), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=1)
    print('WROTE', args.out)

if __name__ == '__main__':
    main()
