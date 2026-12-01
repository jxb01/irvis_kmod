"""Stage 2: is every arm just an approximation of max(IR,VIS)?"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, r'D:/cp_dan/irvis_kmod')
os.chdir(r'D:/cp_dan/irvis_kmod')
import realdata, metrics as M
from nets import FusionNet
from bench_fusion import l_fuse
from audit_baselines import ncie_canonical, op_wta_var, op_lp_maxabs, hp, box

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if DEV.type == 'cuda':
    torch.cuda.set_per_process_memory_fraction(0.45, 0)
else:
    torch.set_num_threads(8)
print('[dev]', DEV, flush=True)
H = W = 128
BS = 8
C = 16

def conv(ci, co, k=3):
    return nn.Conv2d(ci, co, k, padding=k // 2)

class DiffGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv(6, C), nn.GELU(), conv(C, C), nn.GELU(), nn.Conv2d(C, 1, 1))
        self.lam = nn.Parameter(torch.zeros(1))
    def forward(self, a, b):
        hp_a = a - F.avg_pool2d(a, 5, 1, 2)
        hp_b = b - F.avg_pool2d(b, 5, 1, 2)
        ea = F.avg_pool2d(hp_a * hp_a, 5, 1, 2)
        eb = F.avg_pool2d(hp_b * hp_b, 5, 1, 2)
        g = torch.tanh(self.net(torch.cat([a, b, hp_a, hp_b, ea, eb], 1)))
        return (0.5 * (a + b) + 0.5 * g * (a - b)).clamp(1e-3, 1 - 1e-3), g

def get(d, idx):
    return (torch.from_numpy(d['ir'][idx]).unsqueeze(1).to(DEV),
            torch.from_numpy(d['vs'][idx]).unsqueeze(1).to(DEV))

def main():
    t0 = time.time()
    tr = realdata.build_data(4000, H, W, False, 424242)
    ev = realdata.build_data(96, H, W, False, 999123)
    print('[data] %.0fs' % (time.time() - t0), flush=True)

    torch.manual_seed(0)
    teacher = FusionNet(kind='ctx_hp', C=12, J=4, d=8, blocks=2, w=5, heads='img').to(DEV)
    opt = torch.optim.Adam(teacher.parameters(), lr=2e-3)
    rng = np.random.default_rng(0); teacher.train()
    for _ in range(600):
        idx = rng.integers(0, 4000, BS)
        ir, vs = get(tr, idx)
        loss = l_fuse(ir, vs, teacher(ir, vs)['img'])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    teacher.eval()
    n_t = sum(p.numel() for p in teacher.parameters())
    print('[teacher] %d params  %.0fs' % (n_t, time.time() - t0), flush=True)

    torch.manual_seed(1)
    net = DiffGate().to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    rng = np.random.default_rng(1); net.train()
    for _ in range(800):
        idx = rng.integers(0, 4000, BS)
        ir, vs = get(tr, idx)
        with torch.no_grad():
            tgt = teacher(ir, vs)['img']
        out, g = net(ir, vs)
        loss = (out - tgt).abs().mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    net.eval()
    n_m = sum(p.numel() for p in net.parameters())
    print('[diffgate] %d params lam=%.4f  %.0fs' % (n_m, float(net.lam.detach()), time.time() - t0), flush=True)

    outs = {k: [] for k in ('model', 'teacher', 'max', 'min', 'mean', 'wta', 'lp')}
    gs, corrs, losses = [], [], {'max': 0.0, 'model': 0.0, 'teacher': 0.0}
    with torch.no_grad():
        for i in range(0, 96, BS):
            idx = np.arange(i, min(i + BS, 96))
            ir, vs = get(ev, idx)
            f, g = net(ir, vs)
            ft = teacher(ir, vs)['img']
            mx = torch.maximum(ir, vs); mn = torch.minimum(ir, vs)
            outs['model'].append(f[:, 0].cpu().numpy()); outs['teacher'].append(ft[:, 0].cpu().numpy())
            outs['max'].append(mx[:, 0].cpu().numpy()); outs['min'].append(mn[:, 0].cpu().numpy())
            outs['mean'].append((0.5 * (ir + vs))[:, 0].cpu().numpy())
            outs['wta'].append(np.stack([op_wta_var(ev['ir'][j], ev['vs'][j]) for j in idx]))
            outs['lp'].append(np.stack([op_lp_maxabs(ev['ir'][j], ev['vs'][j]) for j in idx]))
            losses['max'] += float(l_fuse(ir, vs, mx)) * len(idx)
            losses['model'] += float(l_fuse(ir, vs, f)) * len(idx)
            losses['teacher'] += float(l_fuse(ir, vs, ft)) * len(idx)
            gs.append(g[:, 0].cpu().numpy())
            sg = torch.sign(ir - vs)[:, 0].cpu().numpy()
            for k in range(len(idx)):
                corrs.append(float(np.corrcoef(g[k, 0].cpu().numpy().ravel(), sg[k].ravel())[0, 1]))
    outs = {k: np.concatenate(v) for k, v in outs.items()}
    gs = np.concatenate(gs)

    print('')
    print('--- closure ---')
    print('  l_fuse at F=max      = %.3e   (lower bound 0)' % (losses['max'] / 96))
    print('  l_fuse at teacher    = %.4f' % (losses['teacher'] / 96))
    print('  l_fuse at diffgate   = %.4f' % (losses['model'] / 96))
    print('  mean|teacher - max|  = %.4f' % np.abs(outs['teacher'] - outs['max']).mean())
    print('  mean|diffgate - max| = %.5f' % np.abs(outs['model'] - outs['max']).mean())
    print('  corr(g, sign(IR-VIS))= %+.3f' % np.mean(corrs))

    d = outs['model'] - outs['max']
    h = np.stack([hp(ev['ir'][i]) + hp(ev['vs'][i]) for i in range(96)])
    lam = float((d * h).sum() / (h * h).sum())
    fit = np.clip(outs['max'] + lam * h, 1e-3, 1 - 1e-3)
    resid = np.abs(fit - outs['model']).mean()
    ss = 1 - ((fit - outs['model']) ** 2).sum() / ((outs['model'] - outs['model'].mean()) ** 2).sum()
    print('  model - max  ≈  lam*(hp_a+hp_b)  ->  lam = %.4f  R2 = %.4f  resid = %.5f' % (lam, ss, resid))

    def score(imgs):
        acc = {k: [] for k in ('MI', 'NMI', 'NCIE_block', 'NCIE', 'Qabf', 'Qp', 'Qy', 'VIF')}
        for i in range(96):
            a, b = ev['ir'][i], ev['vs'][i]
            fm = M.FusionMetrics(a, b)
            mv = fm(np.clip(imgs[i], 0, 1))
            ha, hb = M.entropy(a), M.entropy(b)
            acc['MI'].append(mv['MI']); acc['NMI'].append(mv['MI'] / max(ha + hb, 1e-9))
            acc['NCIE_block'].append(mv['NCIE']); acc['NCIE'].append(ncie_canonical(a, b, np.clip(imgs[i], 0, 1)))
            for k in ('Qabf', 'Qp', 'Qy', 'VIF'):
                acc[k].append(mv[k])
        return {k: float(np.mean(v)) for k, v in acc.items()}

    np.savez(r'D:/cp_dan/irvis_kmod/_audit/model_out.npz', **{k: v for k, v in outs.items()})
    rows = dict(outs)
    rows['max+lam*hp (1p)'] = fit
    cols = ('MI', 'NMI', 'NCIE_block', 'NCIE', 'Qabf', 'Qp', 'Qy', 'VIF')
    res = {}
    for name, imgs in rows.items():
        res[name] = score(imgs)
        print('[scored] %s  %.0fs' % (name, time.time() - t0), flush=True)
    best = {k: max(res, key=lambda n: res[n][k]) for k in cols}
    print('')
    hdr = '%-20s' % 'image' + ''.join('%11s' % c for c in cols)
    print(hdr); print('-' * len(hdr))
    for name in rows:
        line = '%-20s' % name
        for k in cols:
            line += '%10.3f ' % res[name][k] + ('*' if best[k] == name else ' ')
        print(line)
    print('')
    for k in cols:
        print('  %-11s best = %-18s %.4f' % (k, best[k], res[best[k]][k]))
    json.dump({'lam': lam, 'r2': float(ss), 'resid': float(resid), 'params': [n_m, n_t],
               'losses': {k: v / 96 for k, v in losses.items()},
               'corr_sign': float(np.mean(corrs)), 'mean_abs_model_max': float(np.abs(d).mean()),
               'mean': res, 'best': best},
              open(r'D:/cp_dan/irvis_kmod/_audit/model.json', 'w'), indent=1)
    print('total %.0fs' % (time.time() - t0))

if __name__ == '__main__':
    main()