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

## Worked example — PCA-MMD scored on this set

`pca_mmd_test.py` runs the PCA-MMD decomposition of Khodajou-Chokami et al. (the barycentric
three-pass solver, copied verbatim from `03_standalone_vectorized_PCAmmd.ipynb`) on the
physiological set and writes `assets/pcammd_phys_accuracy.png` and
`assets/pcammd_phys_maps_{circular,sector}.png`. Region level, eroded cores, 129 regions,
per-voxel decode with **no denoising**:

| fraction | RMSE | CCC | slope | R² | sd(true) |
|---|---|---|---|---|---|
| f_water | 0.025 | 0.957 | 0.85 | 0.923 | 0.090 |
| f_lipid | 0.023 | 0.970 | 0.90 | 0.945 | 0.099 |
| f_protein | 0.006 | 0.973 | 0.87 | 0.952 | 0.029 |

### Things that will bite you, measured rather than guessed

**The material library must be refitted to this data.** The notebook ships Hamid's PCCT rod HU as
a literal. Those are a scanner calibration, not part of the method, and they do not transfer: using
them unchanged gives f_water RMSE 0.053 (vs 0.025 refitted) and f_protein RMSE 0.045 (vs 0.007).
Fit the endpoints on the calibration cores instead — pure linear mixing, no intercept,
`HU_e = Σ_m f_m · μ_{m,e}`, which fits with a residual standard deviation of 0.79 / 0.60 HU at
70 / 150 keV:

| endpoint | HU 70 keV | HU 150 keV |
|---|---|---|
| water | −2.04 | −2.56 |
| lipid | −111.64 | −76.60 |
| protein | 259.97 | 282.88 |

**Keep Air in the library even though no insert contains air.** The solver's last stage puts every
voxel whose *nearest* library point is the lowest-HU material onto that material's line to water.
That rail is written for air. Drop air and lipid inherits it: 84% of voxels get forced onto the
lipid–water line, protein is zeroed there, and f_protein RMSE goes 0.007 → 0.029. Give it a
water/lipid/protein triangle plus a lipid/air/water triangle.

**The PCA step is mathematically inert.** `numpy.linalg.eigh` returns an orthonormal basis, so the
transform is a rigid rotation plus a translation; barycentric coordinates are affine-invariant and
point-to-edge distances are preserved. Replacing the PCA with the identity changes the recovered
fractions by 7e-15 — machine precision, over all 262144 voxels. PCA buys conditioning, not accuracy;
do not expect it to move any number here.

**The simplex projection costs you the slope.** 20.6% of core voxels land outside the triangle and
are projected back onto it. That projection is one-sided and happens *before* the region mean, so it
is a Jensen bias, not noise: it shrinks the slope to 0.85–0.90. The same decode without the
projection (the unclamped affine inverse) gives slope 1.04 / 1.04 / 0.97. The trade is real in both
directions — clamping *lowers* RMSE for water and lipid (0.025 vs 0.028, 0.023 vs 0.024) and *raises*
it for protein (0.006 vs 0.005). If you report slope, say which one you ran.

### Reproduction details worth pinning

- **Slice.** Score the middle slice: `np.fromfile(...).reshape(3, 512, 512)[1]`. The resulting array
  is indexed `[y, x]`.
- **Erosion.** Region cores are voxels within 11 px of the label centroid for circular inserts and
  7 px for sectors, matching `wlp_decomposition.jl:485` and `:896`. The masks themselves are full
  inserts (see trap 1 above).
- **Error bars are not std/√N.** FBP correlates neighbouring pixels, so N voxels are not N
  independent samples. The integrated autocorrelation of the residual image (region HU minus its own
  mean) along x is `acf_len = 1 + 2·Σ_{d≥1} max(ACF(d), 0) = 1.65` voxels per independent sample, so
  the standard error of the region mean is `per-voxel standard deviation / √(N/1.65)`. Using √N
  understates it by 28%. This is a property of the data, not of any decoder — PCA-MMD itself never
  uses it.
- **`calibration/label_comps.csv` has 65 rows, not 52.** The extra 13 are `deliveredmap`, a display
  thorax. Filter to `noise_sim*` to get the 52 cores quoted above.
