# What does the standard IR/VIS fusion objective actually optimise?

A measurement study of the standard unsupervised infrared / visible fusion objective
and of the 18 no-reference metrics used to evaluate it. Code, raw result files, and —
more usefully — the experiments that failed, with numbers attached.

- Authoritative claim list: [`_audit/CONCLUSIONS.md`](_audit/CONCLUSIONS.md) (C1–C9
  plus a "red lines" section: what this does *not* establish).
- Full narrative log: [`docs/研究记录.md`](docs/研究记录.md) (Chinese, ~48 KB, E1–E27).
- Independent audit report: [`_audit/AUDIT.md`](_audit/AUDIT.md).

**Short version.** The usual loss is `|F - max(A,B)|_1 + |grad F - max(grad A, grad B)|_1`.
Its optimum, within the class of pointwise functions, is `max(A,B) + lambda*(hp_A + hp_B)`
with `hp = x - avgpool(x)` — a closed form that does not depend on the architecture. A
3218-parameter network is reproduced by a **1-parameter** fit at **R^2 = 0.998–0.9999**
across three datasets, and two lines of code beat every trained model *on that loss*.
Correspondingly, each of 18 standard metrics is dominated by a **zero-parameter**
operator, and trained models won **0 of 18** (metric, dataset) slots.

---

## 1. The objective is closed-form (C1, C2)

The first loss term is identically zero at `F = max(A,B)`. The second is not
(`grad max != max grad`), and its only remaining descent direction is to add
high-frequency energy. Hence the minimum sits at

```
F*  ~=  max(A,B) + lambda * (hp_A + hp_B)          hp = x - avgpool(x)
```

Fitting `model - max` against `lambda(hp_A + hp_B)` gives, per dataset:

| dataset | pairs | mean abs err | corr(g, sign(A-B)) | lambda | R^2 |
|---|---|---|---|---|---|
| FLIR-aligned | 96 | 0.00119 | +0.945 | 0.0018 | **0.9996** |
| TNO | 25 | 0.00509 | +0.957 | 0.0190 | **0.9981** |
| RoadScene | 50 | 0.00036 | +0.970 | 0.0009 | **0.9999** |

And the same loss, evaluated on itself:

| dataset | `l_fuse(max)` | gated (3218 params) | teacher (13737 params) |
|---|---|---|---|
| FLIR | **0.01355** | 0.0147 | 0.0219 |
| TNO | **0.0075** | 0.0130 | 0.0206 |
| RoadScene | **0.0091** | 0.0094 | 0.0170 |

Two lines of code beat every trained model on its own objective, in all three
datasets, and the teacher is always the worst — the distilled student is closer to the
optimum than the teacher, i.e. the teacher's structure bought nothing on the objective.

`lambda` varies ~20x across datasets, so the honest statement is not "all architectures
are equivalent" but "**all architectures are equivalent up to one dimension**": the
sharpening strength is the only thing the data decides.

This is why, in our experiments, cross-modal attention, kernel modulation, FiLM,
self-attention, gated branches and plain depth all landed within seed noise of each
other.

## 2. The metrics cannot discriminate (C3–C9)

18 metrics, 9 training-free operators, 3 datasets. For every metric some zero-parameter
operator is the best. Among the 18 (metric, dataset) slots where a model was evaluated
(FLIR 8, TNO 5, RoadScene 5), the model won **zero**.

![metrics dominated by training-free operators](_audit/metric_zoo_heat.png)

*Each column is one metric; the cell marked is the winner. The point of the figure is
that the winners are spread across different rows — no single operator, and in particular
no trained network, is consistently best.*

![what the trivial operators look like](_audit/ops_panel.png)

*The competing training-free operators, as images.*

![winner per metric across three datasets](_audit/three_datasets.png)

*Winner per metric on FLIR / TNO / RoadScene: 12 stable, 6 flip.*

12 of the 18 have a dataset-stable winner, and each has a closed-form reason:

| metric | winner | why it must win |
|---|---|---|
| SCD | mean | identically equal to 2.000, the upper bound |
| SSIM / MS-SSIM / CC | mean | the average image is structurally closest to both sources |
| PSNR | geometric mean | pointwise compromise minimises squared error to both |
| Qp / FMI / NCIEblk | max | keeps the stronger structure of the two |
| Qy / Qabf | Laplacian max-abs | multi-scale abs-max is exactly what the edge model rewards |
| VIF | max + sharpening | VIF is unbounded above |
| EN | local-variance WTA | selection spreads the histogram |
| SF / AG | **random pixel switching** | random seams are counted as detail |

The other 6 flip with the dataset. MI wins with `min` on FLIR, `max` on TNO and WTA on
RoadScene; NMI follows it exactly.

Metrics are mutually inconsistent: among 153 metric pairs, **36% are negatively
correlated**; Spearman(SF, PSNR) = **-0.98**, Spearman(AG, PSNR) = -0.97. Averaging an
energy metric with a similarity metric is adding a positive to a negative, so "best on 4
of 6 metrics" is purchasable by choosing the metric set.

Three of them are unbounded: pure white noise takes SD / SF / AG (0.500 / 2.12 / 0.500),
and VIF rises monotonically with sharpening (lambda=1 -> 2.23, lambda=2 -> 3.55).

## 3. What was learned, and what was not

| mechanism | causal effect (zeroing it after training) | verdict |
|---|---|---|
| cross-modal attention | 0; collapses to a 5x5 local average (82–95% effective positions, centre weight exactly 1/25) | no |
| kernel modulation / dynamic filters | 0; a constant modulation is *exactly* one convolution (2.6e-7), and iso-parameter depth matches it | no |
| learned displacement / resampling | correlation with the true warp +-0.05; zeroing it costs 0.03–0.22 | no |
| fixed high-pass context `other - avgpool(other)` | **-0.39 / -0.46 MI when zeroed** | yes — but it is a filter, not a learned mechanism |
| per-pixel multiplicative gate over two branches | **+1.46 MI** (4.72 with the gate vs 3.26 with the gate fixed at 0.5), learned end-to-end without supervision, gate sd 0.385 | yes |

The gate works where attention did not, for a structural reason: it is multiplicative on
the only output path, so `dL/dg = y_A - y_B` is proportional to the branch disagreement,
whereas the additive attention side path received only **0.3–2%** of the gradient that
reached the convolution path.

Since the pixel target is closed-form, predicting in an embedding space should help. At
this scale it does not — an autoencoder beats cross-modal JEPA:

| encoder (frozen, closed-form ridge probe) | object-vs-background AUC | person-vs-car AUC |
|---|---|---|
| random init | 0.779 | 0.631 |
| **autoencoder (reconstruct pixels)** | **0.869** | **0.680** |
| cross-modal JEPA (predict the other modality) | 0.835 | 0.629 |
| supervised | 0.882 | 0.686 |

JEPA loses on the fine-grained task because its prediction target is the *shared*
component, which is exactly not the discriminative one; at 128x128 there is also little
unpredictable detail worth discarding.


## 3.5 Kernel generation: 15 variants, and why the line is closed

`docs/kernel-generation-line.md` (Chinese) records a separate investigation: should the
convolution kernel be generated per location (or per image) instead of being a fixed
parameter? Fifteen variants were measured on a box-regression task with IoU (never the
no-reference fusion metrics):

| variant | result | baseline |
|---|---|---|
| one conv repeated 4x | **0.704 AUC** | 0.678 (once) / 0.702 (4 distinct layers) |
| kernel regenerated each iteration | 0.688 / 0.080 IoU | 0.704 / 0.080 |
| convolve only at selected locations | 0.665-0.695 | 0.704 |
| build receptive field, then adapt | 0.678-0.695 | 0.682-0.701 |
| hypernetwork capacity x37 | +0.003 | - |
| softmax(Q K^T) over a fixed dictionary | 0.0532 | 0.0532 |
| one predicted kernel per image | 0.0397 | 0.0575 |
| two-stage (optimise kernels, then regress them) | 0.034 | 0.045 (constant field) |
| dense per-location supervision, 3 seeds | 0.0454 +- 0.0116 | 0.0416 +- 0.0034 |

The decisive measurement is an oracle decomposition: freeze the model, and optimise
different things per validation image.

| what is optimised per image | free values | IoU |
|---|---|---|
| nothing | 0 | 0.070 |
| the full per-location kernel field | 4096 | 0.642 |
| the head only | ~20 | 0.136 |
| **the four box numbers only** | **4** | **0.751** |
| the kernel field from **another** image | 0 | **0.021** |

Fitting four numbers beats fitting 4096, and the field does not transfer at all, so the
oracle was measuring **label fitting**, not a useful filter.

Diagnosis: the box label gives 4 constraints on a 4096-value field, so the kernel is
**unidentifiable** — a 4092-dimensional null space, and each image lands at a different
arbitrary point in it. Along the way: the receptive field grows exactly one pixel of
radius per application (2, 3, 5, 9 for 1, 2, 4, 8 applications, identical for shared and
distinct weights); the basis convs receive only 2.8% of the gradient energy while the
coefficient net gets 14.3%, so it is not gradient starvation of "attention"; the demand
is nearly rank-1 (96.9%) and a 4-dimensional basis could cover 99.5% of it, yet the
learned basis covers 21.5% and the produced kernel is orthogonal to the demand
(cos -0.037).

The line is closed for this task. It would only reopen by changing the ratio of
constraints to freedoms: a dense task, a synthetic task where the true kernel is known,
or much stronger dense supervision than the mIoU 0.06 reached here.
## 4. Red lines — what this does NOT establish

Copied from `_audit/CONCLUSIONS.md`, because these are the claims a reader will test:

1. **Not** "max(A,B) is the best fusion". Its SSIM 0.68, Qy 0.67, PSNR 15.3 are all
   worse than `mean` or the Laplacian operators, and it looks worst. The correct claim
   is that the metrics cannot separate max from a real fusion.
2. **Not** "deep networks are useless". No task metric (mAP / mIoU) was ever measured —
   that is the only place a network could win.
3. **Not** "MI is a bad metric" as a theorem. The evidence here is empirical: the winner
   is unstable across datasets and absolute values are not comparable across
   implementations.
4. **Not** "all fusion metrics are invalid". Source-fidelity metrics still measure
   whether source information was copied; the problem is that they treat *copying* as
   *fusing*.
5. **Not** "RoadScene shows generalisation". Its images derive from FLIR (filenames
   `FLIR_00xxx`) and share the training source. Only TNO is independent.
6. **Not** "Qp is comparable with the literature". The `Qp` here puts phase congruency
   into the Qabf preservation model; it is a local variant.

Also: only 171 pairs total (TNO only 25), MSRS is absent, the metric implementations are
local (`NCIE` is a block-NMI stand-in with range (0,2], `Qp` is a variant, `VIF` uses as
many scales as a 128x128 patch supports), and models were trained 400–800 steps with
batch 8 on a laptop GPU — i.e. under-trained, which is one honest reason they lose to
`max`.

## 5. Prior work

The metric critiques are not new:

- *Towards the effectiveness of current objective quality metrics for infrared–visible
  image fusion and the construction of a comprehensive quality metric*, Infrared Physics
  & Technology, 2026.
- *Ranking Image Fusion the Way Humans Do: A Learned Pairwise Preference Metric for
  Infrared-Visible Fusion Assessment*, arXiv 2608.01301.
- *Learning to optimize unsupervised image fusion with learnable loss and fusion
  strategy*, Pattern Recognition, 2026 (DOI 10.1016/j.patcog.2026.113279).

What is added here is the quantitative form of the objective-side argument: the
closed-form optimum, its 1-parameter equivalence across three datasets, and the
observation that trained models do not reach even that optimum.

## 6. Layout

| path | role |
|---|---|
| `_audit/CONCLUSIONS.md` | the claim list, with evidence index and red lines |
| `_audit/audit_zoo.py`, `audit_multi.py`, `audit_model.py`, `transfer.py`, `stab.py`, `fig_*.py` | reproduce every number above |
| `_audit/ops_panel.png`, `metric_zoo_heat.png`, `three_datasets.png` | the figures |
| `docs/研究记录.md` | full narrative log E1–E27 |
| `dl.py`, `unzip_flir.py`, `realdata.py` | fetch and cache FLIR-aligned pairs |
| `data.py` | synthetic generator with genuinely complementary modalities (E1–E24) |
| `nets.py` | backbones: static / cross-attn / FiLM / kernel modulation / warp / high-pass / gated branches |
| `metrics.py`, `diffmetrics.py` | the 18 metrics and their differentiable surrogates |
| `bench_fusion.py` | arm sweep |
| `gated*.py`, `diffgate*.py` | gate experiments (E21–E25) |
| `jepa3.py`, `jepa2.py` | AE vs JEPA vs supervised probe (E26) |
| `probe_*.py` | mechanism diagnostics (attention stats, gradient paths, redundancy) |
| `verify_audit.py` | the closed-form table and operator metrics, standalone |

The remaining `smoke*.py`, `_dbg_*.py` and `*.json` files are the raw scratch of that log;
kept for provenance, not maintained.

## 7. Reproduce

```bash
python dl.py <hf-mirror url> data_raw/flir_aligned.zip 16
python unzip_flir.py
python realdata.py                    # cache 256x320 grayscale arrays

python _audit/audit_zoo.py            # table A: 18 metrics x 9 operators
python _audit/audit_multi.py          # three datasets
python _audit/audit_model.py          # closed-form fit
python _audit/transfer.py             # cross-dataset closed form
python _audit/stab.py                 # MI histogram-bin stability

python verify_audit.py                # standalone spot check
python jepa3.py                       # AE vs JEPA vs supervised
```

Needs `torch` + `torchvision` + `scipy` + `Pillow`. CPU works; the numbers above were
produced on an 8 GB laptop GPU with a 45% VRAM cap.

## 8. License

MIT. The FLIR-aligned images are not redistributed here; `dl.py` fetches them from their
public mirror.