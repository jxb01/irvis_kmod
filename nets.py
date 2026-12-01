"""Backbone arms and head layouts for the IR/VIS fusion test.

Backbone (the mechanism under test) is unchanged from the earlier experiment:

    static  : y = Conv(h)
    xattn   : y = Conv(h) + Wc(c)
    film    : y = Conv(gamma(c)*h + beta(c))
    kmod    : y = Conv(h) + sum_j c_j(x) * Conv_j(h)      <- the proposal
    warp    : y = Conv(h) + Wm(Warp(other, flow(c)))

Head layouts (the question added on top):

    img   one head, trained only by the image fusion loss
    met   one head, trained only by the end-to-end metric loss
    two   two heads off the same trunk: one image head, one metric head, so the
          two objectives never share a set of weights

The "shared" comparison is heads="img" with BOTH losses on that single head: the
image loss and the metric loss then push the same weights in different directions,
and bench.py measures the cosine between their gradients on the trunk.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(cin, cout, k=3):
    return nn.Conv2d(cin, cout, k, padding=k // 2)


class XAttn(nn.Module):
    """Local cross-attention: query from this stream, keys/values from the other."""

    def __init__(self, C, d, w):
        super().__init__()
        self.w = w
        self.q = nn.Conv2d(C, d, 1)
        self.k = nn.Conv2d(C, d, 1)
        self.v = nn.Conv2d(C, d, 1)
        self.scale = d ** -0.5
        # learnable softmax temperature; exp(logtau) = 1 leaves the initial
        # behaviour unchanged, so any effect comes purely from training
        self.logtau = nn.Parameter(torch.zeros(1))

    def forward(self, hq, hkv):
        B, _, H, W = hq.shape
        d = self.q.out_channels
        kk = self.w * self.w
        p = self.w // 2
        k = F.unfold(self.k(hkv), self.w, padding=p).view(B, d, kk, H * W)
        v = F.unfold(self.v(hkv), self.w, padding=p).view(B, d, kk, H * W)
        q = self.q(hq).view(B, d, H * W)
        logits = torch.einsum("bdp,bdkp->bpk", q, k) * self.scale * torch.exp(self.logtau)
        a = logits.softmax(dim=-1)
        self.last_a = a.detach()
        self.last_a_soft = a
        # mean attended offset from the window centre, differentiable: this is the
        # "where does it look" signal that a flow loss can be applied to
        idx = torch.arange(kk, device=a.device, dtype=a.dtype)
        off_r = (idx // self.w) - p
        off_c = (idx % self.w) - p
        self.last_disp = ((a * off_r).sum(-1).view(B, 1, H, W),
                          (a * off_c).sum(-1).view(B, 1, H, W))
        return torch.einsum("bpk,bdkp->bdp", a, v).view(B, d, H, W)


class Block(nn.Module):
    def __init__(self, kind, C, d, J, w, selfattn=False):
        super().__init__()
        self.kind = kind
        self.C = C
        self.J = J
        self.w = w
        self.selfattn = selfattn
        self.dbg = {}
        self._record = False
        self._rec = []
        self._disp = []
        self._attn = []
        self._dbg_on = False
        self._dbg_log = []
        self._mod = []
        self._dv = []
        self._zero_dv = False
        self._zero_hp = False
        self.has_attn = kind in ("xattn", "film", "kmod", "kmodc", "warp",
                                 "kmod_nl", "kmod_sm", "kmod_cross")
        self._kmod_like = kind in ("kmod", "kmodc", "kmod_sm", "kmod_nl",
                                   "kmod_cross", "kmod_pool", "ctx_fix", "ctx_hp")
        if self.has_attn:
            self.xa = XAttn(C, d, w)
        self.base = conv(C, C)
        if kind == "xattn":
            self.wc = nn.Conv2d(d, C, 1)
            nn.init.zeros_(self.wc.weight)
            nn.init.zeros_(self.wc.bias)
        elif kind == "film":
            self.wf = nn.Conv2d(d, 2 * C, 1)
            nn.init.zeros_(self.wf.weight)
            nn.init.zeros_(self.wf.bias)
        elif kind in ("kmod", "kmodc", "kmod_cross", "kmod_sm", "kmod_nl",
                      "kmod_pool", "ctx_fix", "ctx_hp"):
            self.dyn = nn.ModuleList([conv(C, C) for _ in range(J)])
            if kind == "kmod_nl":
                # nonlinear coefficient head: escapes the span of J fixed bases
                self.wc = nn.Sequential(nn.Conv2d(d, 2 * d, 1), nn.GELU(),
                                        nn.Conv2d(2 * d, J, 1))
                nn.init.zeros_(self.wc[2].weight)
                nn.init.zeros_(self.wc[2].bias)
            else:
                dc = C if kind in ("kmod_pool", "ctx_hp") else d
                if kind == "ctx_fix":
                    dc = 2 * C
                self.wc = nn.Conv2d(dc, J, 1)
                if kind == "ctx_fix":
                    self.wd = conv(C, 2, 1)
                    nn.init.zeros_(self.wd.weight)
                    nn.init.zeros_(self.wd.bias)
                nn.init.zeros_(self.wc.weight)
                nn.init.zeros_(self.wc.bias)
            if kind == "kmod_sm":
                # convex combination of the J bases, gated so init is still static
                self.gate = nn.Parameter(torch.zeros(1))
        elif kind in ("ctx_fix", "ctx_hp"):
            if kind == "ctx_fix":
                self.wd = conv(C, 2, 1)
                nn.init.zeros_(self.wd.weight)
                nn.init.zeros_(self.wd.bias)
        elif kind == "warp":
            self.wflow = nn.Conv2d(d, 2, 1)
            nn.init.zeros_(self.wflow.weight)
            nn.init.zeros_(self.wflow.bias)
            self.wmix = conv(C, C)
            nn.init.normal_(self.wmix.weight, 0.0, 0.02)
            nn.init.zeros_(self.wmix.bias)
        self._grid = {}

    def _get_grid(self, H, W, dev, dt):
        key = (H, W, str(dev))
        if key not in self._grid:
            ys = torch.linspace(-1.0, 1.0, H, device=dev, dtype=dt)
            xs = torch.linspace(-1.0, 1.0, W, device=dev, dtype=dt)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            self._grid[key] = torch.stack([gx, gy], dim=-1).unsqueeze(0)
        return self._grid[key]

    def forward(self, h, other):
        if self.selfattn:
            other = h
        y = self.y_of(h, other)
        if self._dbg_on:
            if y.requires_grad:
                y.retain_grad()
            self._dbg_log.append((h, other, y))
        return h + F.gelu(y)

    def y_of(self, h, other, path="full"):
        if self.kind == "static":
            y = self.base(h)
        else:
            if self.kind in ("ctx_fix", "ctx_hp"):
                # High-pass the other modality so the context keeps only what this
                # branch cannot already predict, and allow it to be sampled at a
                # learned sub-pixel offset instead of averaged over the window.
                hp = other - F.avg_pool2d(other, self.w, stride=1, padding=self.w // 2)
                if self.kind == "ctx_hp":
                    c = hp
                else:
                    dv = 3.0 * torch.tanh(self.wd(h))
                    if self._zero_dv:
                        dv = torch.zeros_like(dv)
                    B, _, H, W = h.shape
                    grid = self._get_grid(H, W, h.device, h.dtype)
                    dx = 2.0 * dv[:, 0:1] / max(W - 1, 1)
                    dy = 2.0 * dv[:, 1:2] / max(H - 1, 1)
                    g2 = grid + torch.cat([dx, dy], dim=1).permute(0, 2, 3, 1)
                    s = F.grid_sample(other, g2, mode="bilinear",
                                      padding_mode="border", align_corners=True)
                    if self._zero_hp:
                        hp = torch.zeros_like(hp)
                    c = torch.cat([s, hp], 1)
                    self.dbg["dv"] = dv.detach()
                    self._dv.append(dv)
            elif self.kind == "kmod_pool":
                # parameter-free cross-modal context: the local mean of the other
                # stream.  If this matches the learned attention, learning it was
                # worth nothing.
                c = F.avg_pool2d(other, self.w, stride=1, padding=self.w // 2)
            else:
                c = self.xa(h, other)
                self._disp.append(self.xa.last_disp)
                self._attn.append(self.xa.last_a_soft)
            if self._record:
                self._rec.append(self.xa.last_a)
            if self.kind == "kmodc":
                c = c.mean(dim=(2, 3), keepdim=True).expand_as(c)
            if self.kind == "film":
                gb = self.wf(c)
                y = self.base((1.0 + gb[:, :self.C]) * h + gb[:, self.C:])
                self.dbg["gamma_std"] = y.detach().std()
            else:
                y = self.base(h)
                if self.kind == "xattn":
                    y = y + self.wc(c)
                elif self._kmod_like:
                    if self.kind == "kmod_sm":
                        co = torch.softmax(self.wc(c), dim=1) * self.gate
                    else:
                        co = self.wc(c)
                    src = other if self.kind == "kmod_cross" else h
                    ybase = y
                    ymod = 0.0
                    for j in range(self.J):
                        ymod = ymod + co[:, j:j + 1] * self.dyn[j](src)
                    y = ybase + ymod
                    self.dbg["co"] = co.detach()
                    if path == "full":
                        self._mod.append((ybase, ymod))
                    if path == "conv":
                        # gradient to h follows only the convolutions
                        self.dbg["co"] = co.detach()
                        y = self.base(h)
                        for j in range(self.J):
                            y = y + co.detach()[:, j:j + 1] * self.dyn[j](h)
                    elif path == "attn":
                        # gradient to h follows only the attention query
                        y = self.base(h).detach()
                        for j in range(self.J):
                            y = y + co[:, j:j + 1] * self.dyn[j](h).detach()
                elif self.kind == "warp":
                    fl = 3.0 * torch.tanh(self.wflow(c))
                    B, _, H, W = h.shape
                    grid = self._get_grid(H, W, h.device, h.dtype)
                    dx = 2.0 * fl[:, 0:1] / max(W - 1, 1)
                    dy = 2.0 * fl[:, 1:2] / max(H - 1, 1)
                    g2 = grid + torch.cat([dx, dy], dim=1).permute(0, 2, 3, 1)
                    w = F.grid_sample(other, g2, mode="bilinear",
                                      padding_mode="border", align_corners=True)
                    y = y + self.wmix(w)
                    self.dbg["flow"] = fl.detach()
        return y


class FusionNet(nn.Module):
    def __init__(self, kind="static", C=12, J=4, d=8, blocks=2, w=5,
                 inp="both", heads="img", post=0, ctx_layers=None,
                 fuse="dual", selfattn=False):
        super().__init__()
        self.inp = inp
        self.kind = kind
        self.heads = heads
        nh = 2 if heads == "two" else 1
        self.stem_ir = conv(1, C)
        self.stem_vs = conv(1, C)
        # ctx_layers selects which residual blocks get the conditioning path; the
        # others fall back to a plain convolution, so layer position can be varied
        # at a fixed parameter count inside one family
        self.fuse = fuse
        if fuse == "early":
            self.stem_f = conv(2, C)
        self.blocks = nn.ModuleList([
            Block(kind if (ctx_layers is None or i in ctx_layers) else "static", C, d, J, w,
                  selfattn=selfattn)
            for i in range(blocks)])
        # extra convolutions AFTER fusion: the only place where depth can stand in
        # for cross-modal conditioning, since these layers see both modalities
        self.post = nn.ModuleList([conv(2 * C, 2 * C) for _ in range(post)])
        self.head = nn.Sequential(nn.Conv2d(2 * C, C, 1), nn.GELU(),
                                  nn.Conv2d(C, nh, 1))

    def forward(self, ir, vis):
        if self.inp == "ir":
            vis = torch.zeros_like(vis)
        elif self.inp == "vs":
            ir = torch.zeros_like(ir)
        if self.fuse == "early":
            hh = self.stem_f(torch.cat([ir, vis], 1))
            for blk in self.blocks:
                blk._disp = []
                blk._attn = []
                blk._dbg_log = []
                blk._mod = []
                blk._dv = []
            for blk in self.blocks:
                hh = blk(hh, hh)
            f = torch.cat([hh, hh], 1)
            for pb in self.post:
                f = f + F.gelu(pb(f))
            out = torch.sigmoid(self.head(f)).clamp(1e-3, 1.0 - 1e-3)
            return dict(img=out, met=out, disp=[], attn=[], mod=[], dv=[])
        hi, hv = self.stem_ir(ir), self.stem_vs(vis)
        for blk in self.blocks:
            blk._disp = []
            blk._attn = []
            blk._dbg_log = []
            blk._mod = []
            blk._dv = []
        for blk in self.blocks:
            hi, hv = blk(hi, hv), blk(hv, hi)
        f = torch.cat([hi, hv], 1)
        for pb in self.post:
            f = f + F.gelu(pb(f))
        out = torch.sigmoid(self.head(f))
        # keep the fused image strictly inside (0,1): the metric surrogates divide by
        # pooled gradient / variance sums, and a fully saturated output makes those
        # zero and the loss non-finite.
        out = out.clamp(1e-3, 1.0 - 1e-3)
        disp = [tuple(b._disp) for b in self.blocks]
        attn = [tuple(b._attn) for b in self.blocks]
        mod = [tuple(b._mod) for b in self.blocks]
        dvs = [tuple(b._dv) for b in self.blocks]
        if self.heads == "two":
            return dict(img=out[:, 0:1], met=out[:, 1:2], disp=disp, attn=attn,
                        mod=mod, dv=dvs)
        return dict(img=out, met=out, disp=disp, attn=attn, mod=mod, dv=dvs)


def n_params(net):
    return sum(p.numel() for p in net.parameters())


def trunk_params(net):
    return [p for n, p in net.named_parameters() if not n.startswith("head.")]