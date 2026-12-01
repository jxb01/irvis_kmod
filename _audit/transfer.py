"""Does the closure (model == max + lam*hp) hold when we train on another dataset?"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, r'D:/cp_dan/irvis_kmod')
sys.path.insert(0, r'D:/cp_dan/irvis_kmod/_audit')
os.chdir(r'D:/cp_dan/irvis_kmod')
import metrics as M
import multi
from nets import FusionNet
from bench_fusion import l_fuse
from audit_baselines import hp
from audit_model import DiffGate

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if DEV.type == 'cuda':
    torch.cuda.set_per_process_memory_fraction(0.45, 0)
BS = 8


def crops(d, n, rng):
    H, W = d['ir'].shape[1], d['ir'].shape[2]
    out_i = np.zeros((n, 128, 128), np.float32)
    out_v = np.zeros((n, 128, 128), np.float32)
    for k in range(n):
        j = int(rng.integers(0, d['ir'].shape[0]))
        y = int(rng.integers(0, H - 128 + 1)); x = int(rng.integers(0, W - 128 + 1))
        out_i[k] = d['ir'][j, y:y + 128, x:x + 128]
        out_v[k] = d['vs'][j, y:y + 128, x:x + 128]
    return (torch.from_numpy(out_i).unsqueeze(1).to(DEV), torch.from_numpy(out_v).unsqueeze(1).to(DEV))


def run(name):
    t0 = time.time()
    d = multi.build(name, 256, 320)
    n = d['ir'].shape[0]
    rng = np.random.default_rng(5)
    torch.manual_seed(0)
    teacher = FusionNet(kind='ctx_hp', C=12, J=4, d=8, blocks=2, w=5, heads='img').to(DEV)
    opt = torch.optim.Adam(teacher.parameters(), lr=2e-3)
    teacher.train()
    for _ in range(600):
        ir, vs = crops(d, BS, rng)
        loss = l_fuse(ir, vs, teacher(ir, vs)['img'])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    teacher.eval()
    torch.manual_seed(1)
    net = DiffGate().to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    net.train()
    for _ in range(800):
        ir, vs = crops(d, BS, rng)
        with torch.no_grad():
            tgt = teacher(ir, vs)['img']
        out, g = net(ir, vs)
        loss = (out - tgt).abs().mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    net.eval()
    print('[%s] trained %.0fs  lam=%.4f' % (name, time.time() - t0, float(net.lam.detach())), flush=True)

    keep = {'model': [], 'teacher': [], 'max': []}
    corr, lf = [], {'max': 0.0, 'model': 0.0, 'teacher': 0.0}
    with torch.no_grad():
        for i in range(n):
            ir = torch.from_numpy(d['ir'][i:i + 1]).unsqueeze(1).to(DEV)
            vs = torch.from_numpy(d['vs'][i:i + 1]).unsqueeze(1).to(DEV)
            f, g = net(ir, vs)
            ft = teacher(ir, vs)['img']
            mx = torch.maximum(ir, vs)
            keep['model'].append(f[0, 0].cpu().numpy()); keep['teacher'].append(ft[0, 0].cpu().numpy())
            keep['max'].append(mx[0, 0].cpu().numpy())
            lf['max'] += float(l_fuse(ir, vs, mx)); lf['model'] += float(l_fuse(ir, vs, f))
            lf['teacher'] += float(l_fuse(ir, vs, ft))
            sg = torch.sign(ir - vs)[0, 0].cpu().numpy()
            corr.append(float(np.corrcoef(g[0, 0].cpu().numpy().ravel(), sg.ravel())[0, 1]))
    keep = {k: np.stack(v) for k, v in keep.items()}
    lf = {k: v / n for k, v in lf.items()}
    diff = keep['model'] - keep['max']
    h = np.stack([hp(d['ir'][i]) + hp(d['vs'][i]) for i in range(n)])
    lam = float((diff * h).sum() / (h * h).sum())
    fit = np.clip(keep['max'] + lam * h, 1e-3, 1 - 1e-3)
    r2 = float(1 - ((fit - keep['model']) ** 2).sum() / ((keep['model'] - keep['model'].mean()) ** 2).sum())
    print('  l_fuse  max %.4f  model %.4f  teacher %.4f' % (lf['max'], lf['model'], lf['teacher']))
    print('  mean|model-max| %.5f   corr(g,sign) %+.3f' % (np.abs(diff).mean(), np.mean(corr)))
    print('  model-max = lam*hp : lam %.4f  R2 %.4f' % (lam, r2), flush=True)

    fms = [M.FusionMetrics(d['ir'][i], d['vs'][i]) for i in range(n)]
    rows = {'model': keep['model'], 'teacher': keep['teacher'], '1p': fit}
    res = {}
    for rn, imgs in rows.items():
        acc = {k: [] for k in ('MI', 'Qabf', 'Qp', 'Qy', 'VIF')}
        for i in range(n):
            mv = fms[i](np.clip(imgs[i], 0, 1))
            for k in acc:
                acc[k].append(mv[k])
        res[rn] = {k: float(np.mean(v)) for k, v in acc.items()}
        print('  [%s] %s' % (rn, {k: round(v, 3) for k, v in res[rn].items()}), flush=True)
    return dict(n=n, lam=lam, r2=r2, loss=lf, corr=float(np.mean(corr)),
                mean_abs=float(np.abs(diff).mean()), res=res)


if __name__ == '__main__':
    out = {}
    for nm in ('TNO', 'RoadScene'):
        out[nm] = run(nm)
    json.dump(out, open(r'D:/cp_dan/irvis_kmod/_audit/transfer.json', 'w'), indent=1)
    print('saved')