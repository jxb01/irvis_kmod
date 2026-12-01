"""Dataset adapters for the audit: FLIR-aligned (cached), TNO, RoadScene."""
import os
import numpy as np
from PIL import Image

ROOT = r'D:/cp_dan/irvis_kmod/data_raw/SFDFuse-master/test_img'


def _fit(im, H, W):
    w, h = im.size
    s = max(H / h, W / w)
    im = im.resize((max(W, int(round(w * s))), max(H, int(round(h * s)))), Image.BICUBIC)
    w2, h2 = im.size
    x0, y0 = (w2 - W) // 2, (h2 - H) // 2
    return im.crop((x0, y0, x0 + W, y0 + H))


def list_pairs(name):
    root = os.path.join(ROOT, name)
    d = lambda k: sorted(os.listdir(os.path.join(root, k)))
    irs, vis = d('ir'), d('vi')
    vmap = {os.path.splitext(f)[0]: f for f in vis}
    out = []
    for f in irs:
        stem = os.path.splitext(f)[0]
        if stem in vmap:
            out.append((os.path.join(root, 'ir', f), os.path.join(root, 'vi', vmap[stem])))
    return out


def build(name, H=256, W=320, limit=0):
    ps = list_pairs(name)
    if limit:
        ps = ps[:limit]
    n = len(ps)
    ir = np.zeros((n, H, W), np.float32)
    vs = np.zeros((n, H, W), np.float32)
    for i, (a, b) in enumerate(ps):
        ir[i] = np.asarray(_fit(Image.open(a).convert('L'), H, W), np.float32) / 255.0
        vs[i] = np.asarray(_fit(Image.open(b).convert('L'), H, W), np.float32) / 255.0
    return dict(ir=ir, vs=vs)


if __name__ == '__main__':
    for nm in ('TNO', 'RoadScene'):
        ps = list_pairs(nm)
        print('%-10s %3d pairs  e.g. %s | %s' % (nm, len(ps), os.path.basename(ps[0][0]), os.path.basename(ps[0][1])))
        d = build(nm)
        print('           ir %.3f..%.3f mean %.3f   vs %.3f..%.3f mean %.3f'
              % (d['ir'].min(), d['ir'].max(), d['ir'].mean(), d['vs'].min(), d['vs'].max(), d['vs'].mean()))