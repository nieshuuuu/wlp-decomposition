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

The collagen vertex (135.3, 166.8) HU is the suspect: actual protein sits at (270.6, 290.1) HU, so
the triangle is roughly half the size it needs to be in the protein direction and the data does not
fit inside it. But **fixing the library alone does not fix the method** — see the ladder below.

#### Why collagen and protein differ by a factor of two — they are not the same material

Both numbers come from NIST attenuation data; the tables do not disagree. What differs is the
**density convention attached to the label**, and it is a documented one.

The three basis materials of this test set, with the HU computed by `BasisSimulator` itself:

| material | ρ (g/cm³) | elemental mass fractions | Z/A | ρ_e / ρ_e,water | Z_eff (m=3.5) | HU 70 keV | HU 150 keV |
|---|---|---|---|---|---|---|---|
| water | 1.00 | H 0.1119, O 0.8881 | 0.55509 | 1.0000 | 7.51 | 0.00 | 0.00 |
| lipid | 0.92 | H 0.1190, C 0.7720, O 0.1090 | 0.55821 | 0.9252 | 5.93 | −111.69 | −81.21 |
| protein | 1.35 | H 0.0660, C 0.5340, N 0.1700, O 0.2200, S 0.0100 | 0.53219 | 1.2943 | 6.90 | +270.58 | +290.10 |

Water and lipid are `XrayAttenuation.jl`'s `basis_water` / `basis_lipid`, lipid from Paternò 2020
Table 1 (doi:10.1088/1361-6560/aba7d2). Protein is `protein_WW1986`, Woodard & White 1986, defined
at `wlp_decomposition.jl:65`.

The same library also carries `basis_collagen`: ρ = **1.26** g/cm³, H 0.0344, C 0.7140, N 0.1827,
O 0.0689, which evaluates to **(+136.00, +166.49) HU** — matching the notebook's collagen vertex
(135.30, 166.78) to within 1 HU. So the paper is not using a phantom-specific or hydrated rod; it is
using the standard Paternò collagen basis. `XrayAttenuation`'s own source note explains the density:
Paternò's 1.26 g/cm³ is an *in-tissue effective* density chosen so that a collagen + hydroxyapatite
mixture reproduces measured dry-bone density (2.06 g/cm³), **not** the pure-crystalline 1.35.

Splitting the gap: collagen at 1.26 has ρ_e/ρ_e,water = 1.1725; raised to 1.35 it would be 1.2564;
W&W protein at 1.35 is 1.2943. So **69% of the difference is the density convention and 31% is
composition** (collagen carries much less hydrogen and oxygen and more carbon). That choice is
correct for the bone decomposition it was designed for, and wrong for a soft-tissue third vertex.

Geometrically the collagen vertex sits **55.6% of the way along the water → protein ray, only
4.1° off that ray**: right direction, a little over half the length. So the fraction it reports
against that short vertex over-reads true protein by 1/0.556 ≈ 1.8×. Multiplying the recovered
f_collagen by 0.556 — no refit, purely the vertex-length ratio — moves f_p from RMSE 0.052 / R²
−2.22 to RMSE 0.017 / R² 0.67. The least-squares best scale on this data is 0.450, and the gap
between 0.450 and 0.556 is the 4.1° of direction error plus the clamping.

#### Swapping that one row: `python3 pca_mmd_test.py --protein`

The same run with the Collagen row replaced by (270.6, 290.1) HU and **nothing else touched** —
same five triangles, same air rail, same iodine and hydroxyapatite, same solver. Figures carry a
`_protein` suffix.

| fraction | RMSE | CCC | slope | R² | sd within ROI |
|---|---|---|---|---|---|
| f_water | 0.090 *(was 0.080)* | 0.541 | 0.59 | **−0.000** *(was 0.220)* | 0.163 |
| f_lipid | 0.066 *(was 0.041)* | 0.761 | 0.72 | **0.550** *(was 0.828)* | 0.148 |
| f_protein | 0.026 *(was 0.052)* | 0.705 | **0.94** *(was 1.36)* | **0.210** *(was −2.215)* | 0.025 |

**It fixes protein and breaks water and lipid.** f_p is the channel the wrong vertex was distorting,
and correcting it does exactly what the geometry predicts: the slope goes 1.36 → 0.94, the uniform
positive bias in the f_p error map disappears, RMSE halves, and R² crosses from −2.22 to 0.21. But
f_w drops to R² = 0.000 — literally no better than predicting the mean — and f_l falls from 0.83 to
0.55.

The reason is that the short collagen vertex was making the triangle *fatter*, and a fatter triangle
catches more noisy voxels inside it. Moving the third vertex out to true protein turns the W/L/P
triangle into a thinner sliver, so the share of voxels that fall outside and get projected onto an
edge rises from 43.5% to 47.9%, and the voxels with water pinned to exactly zero go from 42.6% to
47.1%. The clamping bias that costs f_w its slope gets *worse*, not better.

So the wrong endpoint was not simply a defect — it was accidentally compensating. Getting the
physics right in one vertex is necessary but not sufficient; without also removing the clamp or
adding a calibration, correcting it just moves the error between channels.

### What is actually buying the accuracy — `pca_mmd_compare.py`

Five configurations, each changing exactly one thing. R² against the identity line; R² < 0 means the
constant predictor beats the method. Figure: `assets/pcammd_ladder.png`.

| rung | endpoints | solver | f_w | f_l | f_p |
|---|---|---|---|---|---|
| A | Hamid's library | clamped (his) | 0.22 | 0.83 | −2.22 |
| B | theoretical (NIST) | clamped (his) | 0.04 | 0.56 | 0.29 |
| C | theoretical (NIST) | affine, no clamp | **−3.95** | **−1.28** | **−2.26** |
| C+ | theoretical + 2-number HU offset | affine, no clamp | 0.57 | 0.79 | 0.63 |
| D | fitted on 52 cal cores (6 numbers) | affine, no clamp | 0.84 | 0.85 | 0.96 |

**Rung C is the honest calibration-free comparison, and it is worse than Hamid's.** Theoretical NIST
endpoints with a plain affine inverse — nothing fitted on this data — lose to the verbatim notebook
on every fraction. The reason is that the reconstruction sits −3.05 / +1.13 HU off linear-mix theory
at 70 / 150 keV, and with cond(G) ≈ 14 that few-HU offset is amplified into a fraction bias of order
0.2. Hamid's simplex projection *bounds* that damage: a clamped estimator cannot run away, it can
only lose slope. An unclamped affine inverse has no such floor.

**Two calibration numbers recover almost all of it.** Keeping the theoretical endpoints and
subtracting a single global HU offset per energy — two numbers, not a per-material refit — takes
f_w from −3.95 to 0.57 and f_p from −2.26 to 0.63. Six numbers (a full endpoint refit) reaches
0.84 / 0.85 / 0.96.

So the advantage is not the estimator. It is (i) a protein endpoint that is actually protein, and
(ii) a calibration, which turns out to be cheap. Without calibration the clamped solver is the safer
of the two; with even a two-number calibration the unclamped affine inverse overtakes it decisively.
Note also that the clamp *lowers* the standard deviation within a region (0.16 vs 0.29 for f_w) — it
buys variance at the price of bias, which is why rung A's f_l looks respectable while its f_p is
unusable.

### Head to head — two methods x two calibration states (`pca_mmd_2x2.py`)

Complete pipelines on both sides. "Hamid" is his 3-pass clamped barycentric solver on his triangles,
which has no denoising stage. "Shu" runs the **full delivered estimator including the σ_f-weighted
coupled Huber-TV** (λ = 12.12, 25 sweeps, simplex projected once) — ported in `wlp_delivered.py`
straight from `wlp_model_70_150.toml` and verified against `provenance.phys_rmse` to five decimals.
Uncalibrated, "Shu" is the analytic inverse `f = Q⁻¹[1, HU₇₀, HU₁₅₀]` from theoretical endpoints —
**zero fitted numbers** — with the same TV stage. Calibrated means the 52 disjoint calibration cores.
Scoring: eroded cores (11 px circular / 7 px sector), middle slice. Figure: `assets/pcammd_2x2.png`.

| | Hamid, no cal | Hamid, calibrated | Shu, no cal | Shu, calibrated |
|---|---|---|---|---|
| **f_w** R² | 0.549 | 0.923 | −0.608 | **0.924** |
| slope | 0.78 | 0.85 | 0.96 | **1.02** |
| RMSE | 0.061 | 0.025 | 0.114 | 0.025 |
| **f_l** R² | 0.920 | **0.945** | 0.340 | 0.941 |
| slope | 0.96 | 0.90 | 0.92 | **1.02** |
| RMSE | 0.028 | **0.023** | 0.080 | 0.024 |
| **f_p** R² | −1.316 | 0.952 | −0.583 | **0.967** |
| slope | 1.36 | 0.87 | 0.88 | **0.96** |
| RMSE | 0.044 | 0.006 | 0.036 | **0.005** |
| sd of the **delivered** map | 0.153/0.123/0.034 | 0.169/0.153/0.021 | 0.033/0.029/0.007 | 0.038/0.034/0.006 |
| sd of the **raw** decode | 0.153/0.123/0.034 | 0.169/0.153/0.021 | 0.254/0.202/0.052 | 0.222/0.180/0.042 |
| **SEM of the region mean** | 0.0127/0.0103/0.0029 | 0.0141/0.0128/0.0018 | 0.0213/0.0170/0.0043 | 0.0186/0.0151/0.0035 |

#### Three different spreads, and only one of them bounds the plotted point

The error bars plot each column's **own delivered output** — Hamid's raw map (he has no denoising
stage, so his two sd rows are identical) and Shu's TV-smoothed map. Read alone, that row says the
delivered estimator is about 4× tighter (0.038 vs 0.169 on f_w). **That comparison is not an
uncertainty statement and must not be quoted as one.** The three rows say three different things:

- **delivered sd** — a property of the product. It is what a reader of the fraction map sees. TV
  drives it down by construction; a stronger λ would drive it lower still without making anything
  more accurate.
- **raw sd** — how much one voxel is actually worth. Here Shu's is the *larger* of the two
  (0.222 vs 0.169), because the clamp constrains Hamid's decode.
- **SEM of the region mean** — `std(raw)/√(N/acf_len)`, acf_len = 1.65. This is the only one that
  bounds the plotted point, and by it Shu's estimator is the *less* certain of the two
  (0.0186 vs 0.0141 on f_w). It is computed from the raw decode on purpose: TV crushes within-region
  scatter without moving the region mean, so the smoothed map's sd understates the mean's error by
  roughly 5×.

So the delivered map is smoother *and* its region mean is slightly less well pinned. Both are true,
they are not in tension, and quoting the first as if it were the second is the single easiest way to
oversell a denoised decomposition.

**Calibration dominates the estimator.** Within a method, calibration moves f_w R² 0.55 → 0.92
(Hamid) and −0.61 → 0.92 (Shu). Between methods at equal calibration the gap is 0.923 vs 0.924.

**At equal calibration the two are a near-tie on water and lipid** — R² 0.923/0.945 versus
0.924/0.941, RMSE 0.025/0.023 versus 0.025/0.024. Hamid is marginally ahead on f_l. What separates
them is protein (R² 0.967 vs 0.952, RMSE 0.005 vs 0.006) and **slope**: 1.02 / 1.02 / 0.96 versus
0.85 / 0.90 / 0.87. The clamp trades slope for variance, and that trade is bias.

**TV is not a free win you can bolt onto anything.** Applied to Hamid's calibrated output with the
same λ and the same σ_f weight, it makes every fraction *worse*: f_w RMSE 0.025 → 0.030, f_l
0.023 → 0.030, f_p 0.0064 → 0.0072. His clamped decode is already low-variance, so the smoothing
buys nothing and costs bias. On Shu's own calibrated decode TV is roughly neutral for region means
(raw 0.025 / 0.021 / 0.005 → delivered 0.025 / 0.024 / 0.005 — it helps f_w slightly and costs f_l
slightly); the stage exists for the per-voxel map, which is not what this table measures. Where TV
genuinely earns its place is the uncalibrated analytic decode, whose per-voxel noise is largest:
f_w R² −1.72 → −0.61, f_l −0.27 → 0.34.

**Scoring protocol is worth as much as the method.** The same delivered estimator scores f_w RMSE
0.025 on eroded cores and 0.036 on full insert masks — boundary voxels carry partial-volume mixing
that is nonlinear in the decode. `--full` reproduces the harsher numbers; the ranking is unchanged.

### The delivered result as a spreadsheet

`assets/wlp_delivered_recovered_vs_true.xlsx` holds the best result (delivered estimator, calibrated)
in a form you can audit cell by cell. Three sheets:

- **Data** — one row per region (129): scan, label, geometry, voxel count, region-mean HU at both
  energies, true and recovered f_w/f_l/f_p, and the three spreads. The error, SEM and identity-line
  columns are formulas, not pasted numbers.
- **Statistics** — RMSE, R², slope, CCC, bias and the normalised ratios, each an in-cell formula over
  the Data range (`SUMXMY2`, `DEVSQ`, `COVAR`, `VARP`), so editing Data recomputes everything.
  A cross-check row differences them against `provenance.phys_rmse` from `wlp_model_70_150.toml`;
  it agrees to 5×10⁻⁶.
- **Charts** — three recovered-vs-true scatters whose series, error bars and 1:1 line are all cell
  references into Data, so the plots move with the numbers.

`acf_len` is the one blue input cell; the SEM column reads it, so changing it repropagates.

### Can the calibration be computed instead of fitted?

Partly, and the boundary is sharp. `docs/theo_vs_poly2_check.jl` settles it on the same 129 ROIs
(pool-then-decode, so the numbers differ slightly from the table above):

| decoder | fitted numbers | f_w RMSE | f_w bias |
|---|---|---|---|
| analytic Q⁻¹, theoretical endpoints only | 0 | 0.149 | −0.144 |
| + constant HU offset | 2 | 0.057 | −0.045 |
| + affine HU correction, 2 anchors | 4 | 0.062 | +0.049 |
| + affine HU correction, 3 anchors | 4 | 0.035 | +0.017 |
| + affine HU correction, 52 rods | 4 | 0.037 | −0.015 |
| poly2 (ships) | 18 | 0.025 | −0.009 |

The *structure* needs no calibration: with volume-additive mixing and closure, the inverse is exactly
`f = Q⁻¹[1, HU₇₀, HU₁₅₀]`, the two-energy generalisation of the lever rule
`f_l = (μ − μ_w)/(μ_l − μ_w)`. Six endpoint numbers from NIST determine it and nothing is fitted.

What cannot be computed is that **the reconstruction does not return theory HU**. On the 52 rods the
recon is `0.975 × theory − 2.68 HU` at 70 keV and `0.959 × theory + 0.60 HU` at 150 keV — a gain as
well as an offset, from beam hardening and the FBP chain, not from the material physics. And with
cond(G) ≈ 14 that is not a small correction: the same script's sensitivity table gives
`dm = (−2.26, +0.51) HU → df_l = +0.076`. A ~2 HU data-side error becomes a 0.076 error in f_lipid,
which is most of the physiological spread. Two anchors per energy fix gain and offset exactly, so
the calibration burden is 4 numbers, not 18 — but it cannot be zero.

### What the calibration actually fixes, and why a noise model cannot replace it

`calibration_free_test.py`. The calibration corrects **the reconstruction's HU gain and zero**, not
the material physics. Fitted on the 52 rods: recon = 0.9754 × theory − 2.68 HU at 70 keV and
0.9592 × theory + 0.60 HU at 150 keV. The NIST endpoints are right; the FBP chain simply does not
return theory HU, because beam hardening is not in the linear-mixing model.

That error is **systematic**, and the split says so — 94% of the uncalibrated mean squared error is
bias in every fraction:

| | RMSE | bias | bias²/MSE | residual sd |
|---|---|---|---|---|
| f_w | 0.1486 | −0.1444 | 94% | 0.0351 |
| f_l | 0.1114 | +0.1082 | 94% | 0.0266 |
| f_p | 0.0373 | +0.0362 | 94% | 0.0089 |

An empirical noise model describes the last column. It sets error bars, the σ_f TV weight and the
Mahalanobis metric — all valuable, none of which moves a biased point estimate. **A noise model and a
calibration fix orthogonal errors; the noise model cannot stand in for the calibration.**

Two ways to get the correction without known compositions were tested and both fail here:

**Air is not a free anchor in this data.** The background outside the phantom is out-of-FOV padding
(it clips to −1024 HU), not physical air. On a real scan lung or room air is a genuine anchor, but it
sits ~1000 HU from the soft-tissue range and beam hardening is not linear across that span, so a gain
extrapolated from it is not trustworthy where it matters.

**The feasibility constraint does not identify the offset.** Volume fractions cannot be negative, so
in principle one could pick the HU offset that minimises the mean squared negative fraction — an
objective that uses no ground truth at all. Measured:

- *Per voxel*: 82% of soft-tissue voxels decode infeasible at zero offset and stay infeasible at
  every offset tried, because σ(f_w) ≈ 0.28 dwarfs the simplex. The objective is flat to within 5%
  over ±10 HU. No information.
- *Pooled to region means* (noise mostly gone, 35% infeasible at zero offset): the objective is
  smooth but **degenerate in two dimensions** — it runs down a diagonal valley to the edge of any
  grid it is given, and the accuracy where it lands is *worse than doing nothing* (f_w R² −3.62
  versus −1.72 uncalibrated).

| offset | f_w RMSE | f_w R² |
|---|---|---|
| none (theoretical endpoints) | 0.1486 | −1.717 |
| self-calibrated by feasibility | 0.1938 | −3.621 |
| the true recon bias (−2.26, +0.51) | 0.0572 | 0.597 |
| accuracy-optimal single offset (−19.5, −15.0) — needs truth | 0.0351 | 0.849 |

Note the last row: the best single offset is **not** the true bias, and it scores better. A pure
shift is the wrong model for an error that is gain *and* offset, which is exactly why the affine
correction (4 numbers) beats the offset-only one (2 numbers) in the ladder above.

**So the irreducible requirement is two points of known composition per energy — 4 numbers.** A
patient scan does offer candidates (a blood pool for the zero, subcutaneous fat for the scale), and
the 2-anchor rung above shows what that buys: f_w RMSE 0.062 against 0.149 with nothing, 0.035 with
three anchors, 0.025 with the full 18-coefficient surface. Small, but it cannot be zero.

### Where the uncalibrated gap actually comes from — and why it is not a real advantage

Both tables in this section come from `pca_mmd_clamp_attribution.py`.

Rung C above (theoretical endpoints, unclamped affine inverse) scores *worse* than the verbatim
notebook. The obvious reading — "the clamped solver is more robust" — is only a third right. Each
rung below changes exactly one thing; f_w and f_l are comparable throughout because
f_w = 1 − f_l − f_third whatever the third material is called (rows C–F decode the third material as
collagen, so only their f_w and f_l may be compared to truth).

| configuration | f_w R² | f_w RMSE | f_w bias | f_l R² |
|---|---|---|---|---|
| A theoretical W/L/P, affine | −1.717 | 0.1486 | −0.1444 | −0.270 |
| B A but the water vertex → his | −1.802 | 0.1509 | −0.1479 | −0.300 |
| C A but the third vertex → collagen | −0.845 | 0.1225 | −0.1169 | 0.568 |
| D all three vertices → his | −0.612 | 0.1145 | −0.1101 | 0.643 |
| **E D + the clamp (one triangle)** | **0.550** | **0.0605** | **−0.0530** | **0.920** |
| F his full solver (5 triangles, 6 materials) | 0.549 | 0.0605 | −0.0530 | 0.920 |

**E and F are identical to four decimals.** The four extra triangles, iodine, hydroxyapatite and the
air rail contribute exactly nothing on this data. Nothing in his pipeline is missing from a plain
three-material solve.

**The gap is two accidents.** Endpoints (A→D) are worth ΔR² ≈ 1.1: his collagen vertex sits at only
55.6% of the water→protein distance, which balances the two columns of G (138 and 220 HU, versus 138
and 397 for the true protein vertex), dropping cond(G) from 16.9 to 8.1 and the amplification of a
data-side HU offset from |df_w| = 0.099 to 0.085 per unit. Using the *wrong* material happens to
condition the matrix better. Note row B: swapping only his water vertex makes things worse, so his
water offset is not the compensating term.

**The clamp (D→E) is the dominant term, ΔR² = 1.16, and it is a one-sided wall.**

#### What the clamp actually does

The constraint is f_l ≥ 0, f_p ≥ 0, f_l + f_p ≤ 1. The last one *is* f_w ≥ 0 — a wall at f_w = 0.
The opposite wall at f_w = 1 is never reached, since true f_w spans only 0.034–0.425. Per-voxel noise
is σ(f_w) ≈ 0.28, far larger than that whole range, so a large share of voxels lands past the wall
and is pushed back to 0. **The wall can only push estimates up.** It therefore cancels a downward
bias and does nothing at all to an upward one.

To test that rather than assert it: start from the *calibrated* endpoints, where the decode is
unbiased (bias −0.015), then inject a known HU offset of each sign and compare clamped against
unclamped. The injected offset is the controlled variable; the real recon's offset is (−2.26, +0.51).

| injected HU offset | unclamped bias / R² | clamped bias / R² | ΔR² |
|---|---|---|---|
| (0, 0) | −0.015 / 0.906 | +0.009 / 0.923 | +0.017 |
| **(−3, +1)** — the real direction | −0.137 / −1.371 | −0.074 / 0.179 | **+1.550** |
| (+3, −1) — mirrored | +0.107 / −0.480 | +0.106 / −0.434 | +0.046 |
| (−6, +2) | −0.259 / −7.309 | −0.135 / −1.569 | +5.740 |
| (+6, −2) | +0.229 / −5.527 | +0.209 / −4.443 | +1.084 |

Read the bias columns. Pushed **down**, the clamp halves the bias (−0.137 → −0.074). Pushed **up**,
the bias is untouched (+0.107 → +0.106) — the wall is simply not engaged. Hand-check it on one
insert with true f_w = 0.10 and σ = 0.28: the fraction of the voxel distribution below zero is
Φ(−0.10/0.28) = 36% unbiased, Φ(+0.04/0.28) = 56% under a −0.14 bias, Φ(−0.21/0.28) = 23% under a
+0.11 bias. More mass against the wall, more lift.

The real reconstruction reads 2.26 HU *below* linear-mix theory at 70 keV (beam hardening in the FBP
chain). A low HU₇₀ decodes as more lipid and less water, so f_w is biased **down** —
`dm = (−2.26, +0.51) → df_w = −0.099`. That is the favourable direction, by coincidence of the
scanner, not by design.

At zero offset the clamp is still worth +0.017 R², which is genuine variance reduction. But of the
1.16 R² separating rungs D and E, roughly 1.15 is the bias interaction and 0.017 is the variance.

**So this is not a baseline worth matching.** On a chain whose recon HU ran the other way the clamp
would buy 0.046 instead of 1.550. And once the endpoints are calibrated the bias is gone, so the
clamp stops paying and only costs slope: 0.85 clamped versus 1.02 unclamped.

The two methods are making opposite bets, not one considering more than the other: a constraint that
bounds the damage without calibration, versus an unbiased estimator that requires one. The unclamped
side has the same tool available — `decode_feas`'s Mahalanobis projection, kept as a diagnostic
precisely because per-voxel projection costs slope 1.02 → 0.78.

### The PCA step is inert — audited, not assumed

The paper's Equations 4–6 are: mean-centre the N×2 voxel matrix; eigendecompose the covariance
C = WΛWᵀ; project **both the voxels and the material-library vertices** with the same
W ᵀ[· − μ̄]. Λ is defined as "the variance along each principal component direction" and then never
appears again — there is no whitening, no scaling, no dimensionality reduction (2 energies → 2
components).

That makes the transform a rigid motion applied identically to the points and the triangles, so
every downstream quantity is invariant: barycentric coordinates because they are ratios of signed
areas (invariant under *any* invertible affine map — verified at 60-digit precision, agreement to
2.5×10⁻⁶⁰), and centroid distances, edge distances and projection feet because an orthogonal W
preserves Euclidean distance.

Measured over 9 scans × 786,432 voxels × 6 materials × 12 transform and chunk-size variants — 108
comparisons: **zero voxels differ by more than 10⁻¹⁰**, worst case 9.0×10⁻¹⁵, zero pass-index
changes. Removing the PCA, replacing it with an arbitrary rotation, centring only, fitting the PCA
on one slice and applying it to the volume, and changing chunk size from 1000 to 262144 are all
equivalent to float64 rounding. Three adversarial lenses (tolerance algebra, code paths, scope) each
failed to refute it; the knife-edge counterexamples they constructed are amplified rounding and do
not occur in the data.

The paper nevertheless credits the step with accuracy — "the demonstrated improvement can be
attributed to the geometric reorientation achieved through PCA" (p. 13) — and with "PCA's implicit
denoising" (p. 13). Note that in the Methods the numerical-stability claim is attributed to the
**signed-area barycentric formulation** (Eqs. 7–8), not to PCA; the abstract and conclusion merge the
two. No ablation of the PCA step is reported; Figure 1, a scatter plot, is the only evidence offered.

A PCA *would* do work here if it whitened (divide each component by √λ) or reduced dimension — but
whitening by the **data** covariance is still the wrong metric, since that covariance is dominated by
the spread of tissue types rather than by noise. The noise-metric version of this idea is
`decode_feas`'s Mahalanobis projection, which uses Σ estimated from residuals.

### The region standard deviations really are that large

For the highest-water insert (`phys_circular_sim3` label 8, true f_w = 0.425, 1686 voxels), the
recovered f_w has a standard deviation of 0.24–0.30 depending on rung, with a 5th–95th percentile
range of roughly 0 to 0.8. A single voxel carries almost no information about f_w. This is the
per-voxel noise this data was built to expose — the same 0.23 quoted for f_lipid at the top of this
file — not a bug in any decoder. Under the clamped solver the distribution is not even Gaussian: it
is a spike at exactly zero (12.7% of voxels in rung A, 18.5% in rung B) plus a broad tail. See
`assets/pcammd_roi_histogram.png`. Anything that reports a symmetric ±σ for this region is
describing a distribution that does not exist.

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
