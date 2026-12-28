#!/usr/bin/env python3
"""N4 v3 (2026-12-28): per-patch maps + image scores for test_public / test_private / test_private_mixed.

Same frozen-feature PatchCore-lite as v2 (448 input, 28x28 grid, bank <=30000 from train+val good,
top-5% patch distance mean as image score).  Additionally stores the full 28x28 distance map per image
so AU-PRO (official MVTec AD 2 metric) can be computed on test_public, and the private splits can be
scored (ground truth for the private splits is not public; official evaluation is server-side).
"""
import os, re, json, argparse, time
import numpy as np
import torch
import torchvision
import torchvision.transforms.functional as TF

GRID = 28

def list_png(d):
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith('.png')]

def cond_of(path):
    return re.sub(r'^\d+_', '', os.path.basename(path))[:-4]

def make_patches(bb, dev, args):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(dev)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(dev)

    if bb in ('wrn50', 'rn18'):
        if bb == 'wrn50':
            from torchvision.models import wide_resnet50_2, Wide_ResNet50_2_Weights
            m = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1).to(dev).eval()
        else:
            from torchvision.models import resnet18, ResNet18_Weights
            m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).to(dev).eval()
        feats = {}
        def hook(name):
            def f(mod, inp, out):
                feats[name] = out
            return f
        m.layer2.register_forward_hook(hook('l2'))
        m.layer3.register_forward_hook(hook('l3'))

        @torch.no_grad()
        def patches(paths, bs=args.bs):
            outs = []
            for i in range(0, len(paths), bs):
                ims = []
                for p in paths[i:i + bs]:
                    im = torchvision.io.read_image(p).float() / 255.0
                    if im.shape[0] == 1: im = im.repeat(3, 1, 1)
                    elif im.shape[0] == 4: im = im[:3]
                    ims.append(TF.resize(im, [448, 448], antialias=True))
                x = (torch.stack(ims).to(dev) - mean) / std
                x = m.conv1(x); x = m.bn1(x); x = m.relu(x); x = m.maxpool(x)
                x = m.layer1(x); x = m.layer2(x); x = m.layer3(x)
                f2 = feats['l2']; f3 = feats['l3']; feats.clear()
                f3u = torch.nn.functional.interpolate(f3, size=f2.shape[-2:], mode='nearest')
                f = torch.cat([f2, f3u], 1)
                f = torch.nn.functional.adaptive_avg_pool2d(f, args.grid)
                f = torch.nn.functional.normalize(f, dim=1)
                f = f.flatten(2).transpose(1, 2)
                f = torch.nn.functional.normalize(f, dim=2)
                outs.append(f.cpu().numpy().astype(np.float32))
            return np.concatenate(outs, 0)
        return patches

    if bb == 'dinov2':
        import timm
        m = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=False,
                              num_classes=0, dynamic_img_size=True)
        sd = torch.load(args.ckpt, map_location='cpu')
        r = m.load_state_dict(sd, strict=False)
        print('load_state_dict: missing', len(r.missing_keys), 'unexpected', r.unexpected_keys, flush=True)
        m = m.to(dev).eval()
        npre = m.num_prefix_tokens
        g0 = 448 // 14

        @torch.no_grad()
        def patches(paths, bs=args.bs):
            outs = []
            for i in range(0, len(paths), bs):
                ims = []
                for p in paths[i:i + bs]:
                    im = torchvision.io.read_image(p).float() / 255.0
                    if im.shape[0] == 1: im = im.repeat(3, 1, 1)
                    elif im.shape[0] == 4: im = im[:3]
                    ims.append(TF.resize(im, [448, 448], antialias=True))
                x = (torch.stack(ims).to(dev) - mean) / std
                f = m.forward_features(x)[:, npre:, :]
                f = f.transpose(1, 2).reshape(f.shape[0], f.shape[2], g0, g0)
                f = torch.nn.functional.adaptive_avg_pool2d(f, args.grid)
                f = torch.nn.functional.normalize(f, dim=1)
                f = f.flatten(2).transpose(1, 2)
                f = torch.nn.functional.normalize(f, dim=2)
                outs.append(f.cpu().numpy().astype(np.float32))
            return np.concatenate(outs, 0)
        return patches

    raise ValueError(bb)


def mindist(P, bank, ch=4000):
    q = P.reshape(-1, P.shape[-1])
    mind = np.empty(q.shape[0], np.float32)
    B = bank.T
    for i in range(0, q.shape[0], ch):
        mind[i:i + ch] = 1.0 - (q[i:i + ch] @ B).max(1)
    return mind.reshape(P.shape[0], P.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/home/user/ZHAO/datasets/MVTec_AD_2/extracted/mvtec_ad_2')
    ap.add_argument('--outdir', default='/home/user/ZHAO/n4_pilot/v3')
    ap.add_argument('--bb', required=True, choices=['wrn50', 'rn18', 'dinov2'])
    ap.add_argument('--ckpt', default='/home/user/ZHAO/n4_pilot/dinov2_vits14_pretrain.pth')
    ap.add_argument('--bank', type=int, default=30000)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--grid', type=int, default=GRID)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--scenes', default='')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    dev = args.device
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    patches = make_patches(args.bb, dev, args)
    scenes = [s for s in sorted(os.listdir(args.root)) if os.path.isdir(os.path.join(args.root, s))]
    if args.scenes:
        scenes = [s for s in scenes if s in args.scenes.split(',')]
    P_ = args.grid * args.grid
    k = max(1, int(round(0.05 * P_)))
    for sc in scenes:
        t0 = time.time()
        tr = list_png(os.path.join(args.root, sc, 'train', 'good')) + \
             list_png(os.path.join(args.root, sc, 'validation', 'good'))
        Ptr = patches(tr)
        flat = Ptr.reshape(-1, Ptr.shape[-1])
        if flat.shape[0] > args.bank:
            bank = flat[rng.choice(flat.shape[0], args.bank, replace=False)]
        else:
            bank = flat
        variants = {}
        # public: good then bad, condition from filename
        g = list_png(os.path.join(args.root, sc, 'test_public', 'good'))
        b = list_png(os.path.join(args.root, sc, 'test_public', 'bad'))
        variants['test_public'] = dict(paths=g + b,
                                       y=np.array([0] * len(g) + [1] * len(b), np.int8),
                                       cond=np.array([cond_of(p) for p in g + b]))
        for sp in ('test_private', 'test_private_mixed'):
            ps = list_png(os.path.join(args.root, sc, sp))
            variants[sp] = dict(paths=ps, y=None, cond=np.array([cond_of(p) for p in ps]))
        for sp, v in variants.items():
            P = patches(v['paths'])
            mind = mindist(P, bank)
            score = np.sort(mind, 1)[:, -k:].mean(1)
            payload = dict(score=score.astype(np.float32),
                           maps=mind.reshape(-1, args.grid, args.grid).astype(np.float16),
                           names=np.array([os.path.basename(p) for p in v['paths']]),
                           cond=v['cond'])
            if v['y'] is not None:
                payload['y'] = v['y']
            np.savez_compressed(os.path.join(args.outdir, 'v3_%s_%s_%s.npz' % (args.bb, sp, sc)), **payload)
            print(sc, sp, 'N', len(v['paths']), 'score_med %.4f' % float(np.median(score)),
                  't=%.1fs' % (time.time() - t0), flush=True)
    print('DONE', args.bb, flush=True)


if __name__ == '__main__':
    main()
