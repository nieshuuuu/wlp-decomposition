# WLP dual-energy CT test set — water / lipid / protein ground truth

Simulated QRM-thorax dual-energy CT with **known volume fractions** in every insert. Source:
`MolloiLab/wlp-decomposition`.

## What to compare — please read this first

With two energies, three materials, and the closure `f_w + f_l + f_p = 1`, the system is exactly
determined and exactly **affine**:

```
f = Q^-1 · [1, HU70, HU150]        Q built from the endpoint HU of the three basis materials
```

That is the two-material lever rule `f_l = (mu - mu_w)/(mu_l - mu_w)` extended to a second energy.
We verified on this data that the reconstruction obeys linear mixing: reconstructed HU minus
linear-mix theory is **-5 HU with a standard deviation below 1 HU** across all 129 regions, spanning
the full composition range. So the *mean* estimator is not where methods differ — any correct
decomposition converges to this same affine inverse, and comparing accuracy numbers mostly measures
how each method handles noise.

**Where methods actually differ is the error distribution.** `Q^-1` amplifies HU error into fraction
error at about 0.028 per HU. With the noise here (sigma_70 = 9.7 HU, sigma_150 = 2.3 HU, rho = 0.79)
that is a **per-voxel standard deviation of 0.23 in f_lipid**, against a physiological f_lipid range of
only 0.44 — a single voxel's decode has a signal-to-noise ratio near 2. Pooled over a ~1250-voxel
region the noise floor drops to 0.006, while the realized region-level error is 0.024, so region
accuracy is systematics-limited and per-voxel accuracy is entirely noise-limited.

So the questions worth answering with this data are:

1. Does your method report a per-voxel uncertainty, and is it **calibrated** — does predicted sigma
   match realized error?
2. Is the residual Gaussian, or skewed / heavy-tailed?
3. Is it heteroscedastic in HU, and does it stay calibrated near the simplex boundary where the
   feasibility constraint bites?

Accuracy numbers are included below only as a sanity check that a decode is wired up correctly.

## Format

Headerless little-endian binaries, dimensions in the filename, column-major (x fastest, then y,
then z). `512 x 512 x 3`, pixel **0.742 mm** (380 mm FOV / 512), 3 slices.

| kind | filename pattern | dtype |
|---|---|---|
| VMI 70 keV | `<scan>_vmi70keV_512x512x3_float32.raw` | float32, **Hounsfield units** |
| VMI 150 keV | `<scan>_vmi150keV_512x512x3_float32.raw` | float32, **Hounsfield units** |
| insert mask | `labels_<geometry>_512x512x3_uint8.raw` | uint8, label id |
| ground truth | `label_comps.csv` | `scan,label,f_water,f_lipid,f_protein` |

`physiological/` — score on this. Compositions drawn from Woodard & White 1986 adipose (lipid >= 50%),
the regime real pericoronary fat occupies. 5 circular scans (13 hex-packed circular inserts of
diameter 19.9 mm, labels 8-20) + 4 sector scans (16 sectors, 8 angular x 2 radial, labels 8-23) =
**129 regions**.

`calibration/` — 52 cores, disjoint, wider composition spread. Use if your method needs to fit
anything. Do not score on it.

## Reading it

```python
import numpy as np, pandas as pd
hu70 = np.fromfile('physiological/phys_circular_sim1_vmi70keV_512x512x3_float32.raw',
                   np.float32).reshape(3, 512, 512)
lab  = np.fromfile('physiological/labels_circular_512x512x3_uint8.raw', np.uint8).reshape(3, 512, 512)
gt   = pd.read_csv('physiological/label_comps.csv')   # f_water + f_lipid + f_protein == 1
roi  = hu70[lab == 8].mean()
```

Labels **0-5 are the phantom background** (fat ring, muscle, lung, bone, spine) with no composition
entry. Only labels **>= 8** are inserts and appear in `label_comps.csv`. One mask serves every scan of
that geometry — insert *positions* are fixed, *compositions* differ per scan. Files with
`deliveredmap` in the name are for map figures; ignore them.

## Three things that will bite you

1. **The masks are full inserts, not eroded cores** (~310 mm², the complete 19.9 mm disk). Boundary
   voxels carry partial-volume mixing that is nonlinear in the decode. Erode ~2-3 px (to ~225 mm²)
   before pooling region means.
2. **70/150 keV is ill-conditioned for three materials** — the lipid and protein directions in
   (HU70, HU150) are nearly anti-parallel, cond(G) ~ 17. Protein is the weakest fraction everywhere.
   That is the physics of the energy pair, not a defect of any particular method.
3. **Ground truth is volume fraction, not mass fraction**, summing to exactly 1. f_water is floored at
   0.02 in the sampler, so there are no pure lipid or protein rods.

## Sanity-check numbers

Region level, eroded cores, 129 regions, using a quadratic surface in (HU70, HU150) fit on the 52
calibration cores. Its quadratic terms are near-inert — the surface is the affine inverse above plus a
small offset:

| fraction | CCC | slope | RMSE |
|---|---|---|---|
| f_water | 0.964 | 1.02 | 0.025 |
| f_lipid | 0.972 | 1.02 | 0.024 |
| f_protein | 0.983 | 0.96 | 0.005 |

Acquisition: 80/140 kVp, 984 views, no bowtie, distance-driven projector, FBP, then virtual
monoenergetic synthesis at 70 and 150 keV. Noise is on; each scan has an independent noise realization.

## Worked example — PCA-MMD run unchanged on this set

`pca_mmd_test.py` runs the PCA-MMD decomposition of Khodajou-Chokami et al. exactly as
`03_standalone_vectorized_PCAmmd.ipynb` ships it — same six-material library, same five triangles,
same HU clip, same three-pass barycentric solver. **Only the input images are swapped.** Nothing
from this repository is fed into the method; the ground truth is used to score the output and
never to fit it. Readout is the only correspondence its library admits: Water → f_w, Lipid → f_l,
Collagen → f_p. Figures: `assets/pcammd_phys_accuracy.png`,
`assets/pcammd_phys_maps_{circular,sector}.png`.

Region level, full insert masks, all 129 regions:

| fraction | RMSE | CCC | slope | R² | sd(true) | sd within ROI |
|---|---|---|---|---|---|---|
| f_water | 0.080 | 0.621 | 0.64 | 0.220 | 0.090 | 0.164 |
| f_lipid | 0.041 | 0.909 | 0.86 | 0.828 | 0.099 | 0.142 |
| f_protein | 0.052 | 0.458 | 1.36 | **−2.215** | 0.029 | 0.037 |

**f_protein has a negative R², so the constant predictor beats it.** Only f_lipid is usable, and
even there the slope is 0.86 against a region-level RMSE of 0.041. The standard deviation inside a
region is 0.16 / 0.14 / 0.04 — bigger than the entire physiological spread of the truth in every
channel, which is what the confetti in the recovered maps is showing.

### Why — the mechanism, read off the output

The solver never leaves the fat–muscle triangle T5 (water, lipid, collagen), and iodine, HAp and air
take essentially nothing (mean fractions 0.0000 / 0.0000 / 0.0005). But 43.5% of voxels fall outside
every triangle and are projected onto an edge, and the edge they land on is almost always the
collagen–lipid one:

| assigned materials | share of voxels |
|---|---|
| Water + Collagen + Lipid | 50.0% |
| **Collagen + Lipid (water pinned to exactly 0)** | **42.6%** |
| Air + Water + Lipid | 6.5% |

So on 42.6% of voxels water is set to zero, not estimated. That single fact produces every number in
the table: it drags the region-mean f_w down (slope 0.64, R² 0.22), and the water that was removed
has to go somewhere, so it is absorbed as collagen — which is why recovered f_protein spans
[0.018, 0.218] against a true range of [0.001, 0.132] and sits above the identity line everywhere.
The f_p error map is uniformly positive for this reason.

This is a library problem, not a solver problem. The collagen vertex (135.3, 166.8) HU and the lipid
vertex (−112.0, −81.1) HU come from Hamid's PCCT rods; the physiological inserts here are fatty
soft tissue whose true composition simply does not lie inside the triangle those vertices span.
Refitting the three endpoints on the 52 calibration cores — the same solver, only the library
changed — moves f_water RMSE 0.080 → 0.025 and f_protein 0.052 → 0.006. **That refit is a different
experiment** and is not what the table above reports.

### Reproduction details worth pinning

- **Layout.** `np.fromfile(...).reshape(3, 512, 512)`; each slice is indexed `[y, x]`. The maps above
  show the middle slice, index 1; the scoring pools all three.
- **The masks are full inserts** (1686 voxels each), used unmodified here. Eroding ~2–3 px is the
  right move for a method being tuned, but it is a change to the protocol, so it is not applied to
  this verbatim run.
- **The notebook clips HU to ≥ −1024** before decomposing (cell 9). Keep it — it is part of the
  pipeline, and dropping it lets out-of-FOV padding drag the PCA fit.
- **The PCA step is mathematically inert.** `numpy.linalg.eigh` returns an orthonormal basis, so the
  transform is a rigid rotation plus a translation; barycentric coordinates are affine-invariant and
  point-to-edge distances are preserved. Replacing the PCA with the identity changes the recovered
  fractions by 7e-15 over all 262144 voxels. PCA buys conditioning, not accuracy — do not expect it
  to move any number here.
- **Error bars are the standard deviation within each region**, not the standard error of the region
  mean. The two differ by √n_eff and tell different stories: the standard deviation says what one
  voxel is worth, the standard error says how well the region mean is pinned. If you do want the
  latter, note that FBP correlates neighbouring pixels, so N voxels are not N independent samples —
  the integrated autocorrelation of the residual image is 1.65 voxels per independent sample, and
  dividing by √N instead of √(N/1.65) understates the error by 28%.
- **`calibration/label_comps.csv` has 65 rows, not the 52 quoted above.** The extra 13 are
  `deliveredmap`, a display thorax. Filter to `noise_sim*`.
