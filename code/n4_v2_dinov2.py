#!/usr/bin/env python3
"""N4 v2 third backbone (2026-12-27): DINOv2 ViT-S/14 (self-supervised, timm) PatchCore-lite scores.

同 v2 口径（wide_resnet50_2 / resnet18）：448 输入、28×28 grid、每图 784 个 patch（L2 归一化）、
记忆库 ≤30000 个 good patch、top 5% patch 余弦距离均值作每图分数；
每条件 good 分布 iqr_ratio、位置平移 delta、固定 t95 与 MAT(t95+delta) 的 TPR/FPR、AUROC。
输出: v2_dinov2_shift.json + v2_dinov2_scores_<scene>.npz
"""
import os, re, json, argparse
import numpy as np
import torch
import torchvision
import torchvision.transforms.functional as TF
import timm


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
    ap.add_argument('--out', default='/home/user/ZHAO/n4_pilot/v2_dinov2_shift.json')
    ap.add_argument('--ckpt', default='/home/user/ZHAO/n4_pilot/dinov2_vits14_pretrain.pth')
    ap.add_argument('--bank', type=int, default=30000)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--grid', type=int, default=28)
    args = ap.parse_args()
    dev = 'cuda:0'
    torch.manual_seed(0); rng = np.random.default_rng(0)

    m = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=False,
                          num_classes=0, dynamic_img_size=True)
    sd = torch.load(args.ckpt, map_location='cpu')
    r = m.load_state_dict(sd, strict=False)
    print('load_state_dict: missing', len(r.missing_keys), 'unexpected', r.unexpected_keys, flush=True)
    m = m.to(dev).eval()
    npre = m.num_prefix_tokens
    g0 = 448 // 14  # 32
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(dev)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(dev)

    @torch.no_grad()
    def patches(paths, bs=args.bs):
        """(N, grid*grid, 384) float32 numpy"""
        outs = []
        for i in range(0, len(paths), bs):
            ims = []
            for p in paths[i:i + bs]:
                im = torchvision.io.read_image(p).float() / 255.0
                if im.shape[0] == 1: im = im.repeat(3, 1, 1)
                elif im.shape[0] == 4: im = im[:3]
                ims.append(TF.resize(im, [448, 448], antialias=True))
            x = (torch.stack(ims).to(dev) - mean) / std
            f = m.forward_features(x)[:, npre:, :]          # (B, 1024, 384)
            f = f.transpose(1, 2).reshape(f.shape[0], f.shape[2], g0, g0)
            f = torch.nn.functional.adaptive_avg_pool2d(f, args.grid)  # (B, 384, 28, 28)
            f = torch.nn.functional.normalize(f, dim=1)
            f = f.flatten(2).transpose(1, 2)                # (B, 784, 384)
            f = torch.nn.functional.normalize(f, dim=2)
            outs.append(f.cpu().numpy().astype(np.float32))
        return np.concatenate(outs, 0)

    out = {}
    for sc in sorted(d for d in os.listdir(args.root) if os.path.isdir(os.path.join(args.root, d))):
        tr = list_cond(args.root, sc, 'train/good') + list_cond(args.root, sc, 'validation/good')
        Ptr = patches([p for p, _ in tr])
        flat = Ptr.reshape(-1, Ptr.shape[-1])
        if flat.shape[0] > args.bank:
            sel = rng.choice(flat.shape[0], args.bank, replace=False)
            bank = flat[sel]
        else:
            bank = flat
        tests = [(p, c, 0) for p, c in list_cond(args.root, sc, 'test_public/good')] + \
                [(p, c, 1) for p, c in list_cond(args.root, sc, 'test_public/bad')]
        Pte = patches([t[0] for t in tests])
        Nte, P, D = Pte.shape
        q = Pte.reshape(-1, D)
        mind = np.empty(q.shape[0], np.float32)
        CH = 4000
        B = bank.T
        for i in range(0, q.shape[0], CH):
            dots = q[i:i + CH] @ B
            mind[i:i + CH] = 1.0 - dots.max(1)
        mind = mind.reshape(Nte, P)
        k = max(1, int(round(0.05 * P)))
        score = np.sort(mind, 1)[:, -k:].mean(1)

        y = np.array([t[2] for t in tests]); cnd = np.array([t[1] for t in tests])
        res = {'n_train': len(tr), 'n_test': len(tests), 'bank': int(bank.shape[0]), 'k': k, 'conds': {}}
        conds = sorted(set(cnd))
        for c in conds:
            mm = cnd == c
            res['conds'][c] = dict(n_good=int((y[mm] == 0).sum()), n_bad=int((y[mm] == 1).sum()),
                                   auroc=round(auc(y[mm], score[mm]), 3),
                                   good_med=round(float(np.median(score[mm][y[mm] == 0])), 4),
                                   bad_med=round(float(np.median(score[mm][y[mm] == 1])), 4))
        reg_good = score[(cnd == 'regular') & (y == 0)]
        t95 = float(np.percentile(reg_good, 95)) if len(reg_good) else float(np.percentile(score[y == 0], 95))
        res['t95'] = round(t95, 4)
        g_reg = score[(cnd == 'regular') & (y == 0)]
        m0 = float(np.median(g_reg)); iqr0 = float(np.percentile(g_reg, 75) - np.percentile(g_reg, 25))
        res['clean_med'] = round(m0, 4); res['clean_iqr'] = round(iqr0, 4)
        for c in conds:
            cc = res['conds'][c]; mm = cnd == c
            g = score[mm][y[mm] == 0]; b = score[mm][y[mm] == 1]
            cmed = float(np.median(g))
            ciqr = float(np.percentile(g, 75) - np.percentile(g, 25)) if len(g) > 1 else float('nan')
            delta = cmed - m0
            t_mat = t95 + delta
            cc['tpr'] = round(float((b > t95).mean()), 3)
            cc['fpr'] = round(float((g > t95).mean()), 3)
            cc['med'] = round(cmed, 4)
            cc['delta'] = round(delta, 4)
            cc['iqr_ratio'] = round(ciqr / iqr0, 3) if iqr0 > 0 and ciqr == ciqr else None
            cc['tpr_mat'] = round(float((b > t_mat).mean()), 3)
            cc['fpr_mat'] = round(float((g > t_mat).mean()), 3)
        np.savez(os.path.join(os.path.dirname(args.out), f'v2_dinov2_scores_{sc}.npz'),
                 score=score.astype(np.float32), y=y.astype(np.int8), cond=cnd)
        out[sc] = res
        print(sc, json.dumps(res['conds']), flush=True)
    json.dump(out, open(args.out, 'w'), indent=1)
    print('WROTE', args.out)


if __name__ == '__main__':
    main()
