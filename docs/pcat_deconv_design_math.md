# The math of `pcat/pcat_deconv_design.jl`

How the Oxford clinical FAI HU gradient becomes the phantom's tissue-domain water/lipid/protein
composition. Single source of truth for the algorithm; the script is the implementation.

---

## §0. What is, and is not, an image operation

There is **no image-domain processing in this algorithm.** It operates on a table of 20 numbers.

The only step that ever touches a reconstructed image is §2, where the blur width `σ` is measured
off the simulation's own radial HU profile. Everything after that is a 20-point curve fit and an
weighted mean over a prior cloud. In particular there is no deconvolution filter, no Wiener
filter, no Richardson–Lucy, no unsharp mask, and nothing is applied to a voxel grid.

This matters because "deconvolution" invites the wrong mental model. The output is not a corrected
image. It is a **pre-distorted design specification**: the composition you put *into* the phantom so
that simulating it — which blurs once — returns the clinical curve.

---

## Known

| symbol | meaning | value |
|---|---|---|
| `d_i` | distance from the vessel wall, layer `i` | `1, 2, …, 20` mm (`N = 20`) |
| `y_i` | clinical HU at layer `i` | `-75.37 … -88.08` (healthy) |
| `s_i` | standard error of the **cohort mean** HU at layer `i` | `1.00 … 1.75` HU |
| prior | Woodard-1986 adipose composition cloud | 200k draws, seed `20260727` |
| `HU_w` | water endpoint | `0` by definition |
| `HU_l` | lipid endpoint at `E_eff = 70` keV | `-111.69` |
| `HU_p` | protein endpoint at `E_eff = 70` keV | `+270.58` |
| `σ` | in-plane radial blur width | `1.05` mm (fitted, §2) |

## Want to know

The tissue-domain volume fractions `(f_w, f_l, f_p)_i` for each of the 20 layers, in each of the
two groups (healthy, diseased) — the numbers written into
`pcat_ct/oxford_deconvolved_composition.csv` and used as the phantom's ground truth.

## Assumptions

- **A1.** The clinical radial profile is the tissue profile convolved once with a 1-D Gaussian in
  the radial coordinate. *(This is the load-bearing modelling assumption, and §11 shows it does
  almost no work at the fitted parameters.)*
- **A2.** The tissue profile is smooth and monotone — a diffusion-like lipid gradient away from the
  vessel — so three parameters suffice. *(The selected Gaussian family of §3 is this assumption
  taken literally: it is the heat kernel, the profile of a wall-localized source spread by
  diffusion.)*
- **A3.** No vessel-wall term. The Oxford measurement is gated to `[-190, -30]` HU, so voxels
  contaminated by the `+43` HU wall were already excluded upstream; including a wall in the blur
  overshoots the clinical curve by about `18` HU at `r = 1–2` mm.
- **A4.** `μ` is volume-additive and water is the HU zero, so HU is **exactly** barycentric in the
  volume fractions. This is not an approximation.
- **A5.** Adipose composition at a given HU is distributed as the Woodard-1986 cloud. This is the
  only closure — it is a measured statement about adipose tissue, and it is applied **once**, to the
  tissue HU. Nothing is computed in the clinical composition domain and nothing is carried between
  domains.
- **A6.** `s_i` is the standard error of the **mean over a cohort of >100 patients**, not a
  single-patient standard deviation. Weighting by `1/s_i²` therefore fits the *cohort mean curve*,
  which is the right target for a phantom of "the average patient" — but the per-patient standard
  deviation is `s_i · sqrt(N_patients)`, of order `10–18` HU. Every correction computed below is an
  order of magnitude smaller than the population it represents.

---

## §1. The blur operator

Discretise the radial axis on `r_1 … r_n` (the script uses `-6.0 : 0.1 : 30.0`, `n = 361`, extending
inside the wall so the blur sees the real edge). The blur is a row-normalised Gaussian:

$$W_{ij} \;=\; \frac{\exp\!\big[-(r_i - r_j)^2 / 2\sigma^2\big]}{\sum_{k} \exp\!\big[-(r_i - r_k)^2 / 2\sigma^2\big]}$$

**Why row-normalised.** The grid is finite. Without dividing by the row sum, points near either end
lose kernel mass and a constant profile would not map to itself. Normalising makes each output a
weighted *mean* of the input, so

$$W\mathbf{1} = \mathbf{1}$$

which is the identity the whole of §5 rests on.

## §2. Measuring `σ` — the only step that reads an image

Take the simulation's own radial HU profile: `m^(v)` measured, `t^(v)` the phantom's per-label
theoretical HU binned identically, for vessel `v`. Fit one scalar:

$$\hat\sigma \;=\; \arg\min_{\sigma}\; \frac{1}{|K|}\sum_{v \in \{\mathrm{rca1},\,\mathrm{lcx}\}}\; \sum_{i \in K} \Big[ \big(W_\sigma\, t^{(v)}\big)_i - m^{(v)}_i \Big]^2$$

with the window `K` = the bins satisfying `-1 mm <= r_i <= 6 mm`, and `σ` scanned over
`0.05 : 0.025 : 2.5`.

**Why a window.** Beyond `6` mm the profile is flat and carries no information about blur; inside
`-1` mm you are in the lumen. **Why those two vessels.** Thick fat cuffs, full radial span, no lung
on the outside — they are the cleanest step edges available.

**Caveat on record.** `σ̂ = 1.05` mm (FWHM `2.473` mm) is an *effective radial* width: it absorbs the
vessel's curvature, the chamfer distance transform, the `0.352` mm binning and the `0.5` mm phantom
raster on top of the true point spread. Direct edge-spread measurement across straight
high-contrast interfaces in the same reconstruction gives FWHM `1.00–1.12` mm, i.e. `σ ≈ 0.45` mm.
§11 shows the difference does not propagate.

## §3. The tissue model — three knobs

Two three-parameter families are fitted; the **selected** one (`PCAT_PROFILE_MODEL`, default
`gauss`) feeds everything downstream, and the other is kept as the printed and plotted reference:

$$T_{\mathrm{gauss}}(r;\,A,B,s) \;=\; A + B\,e^{-\max(r,0)^2/(2s^2)}$$

$$T_{\mathrm{exp}}(r;\,A,B,s) \;=\; A + B\,e^{-\max(r,0)/s}$$

`A` is the far-field asymptote, `A + B` the value at the wall surface, `s` the width (Gaussian:
inflection radius; exponential: decay length). `max(r,0)` continues the fat profile inward as a
constant rather than adding a wall (A3).

**Why the Gaussian is the default.** Its slope is zero at `r = 0` — the observed near-wall
plateau — with the inflection at `r = s` and a tail that flattens toward `A`. An exponential's
slope is *maximal* at the wall, so one decay length cannot be simultaneously plateau-like at the
wall, fast mid-range, and flat far-field. The Gaussian is also the heat kernel — A2 taken
literally. Measured on the clinical curves (§9): residual `0.47` vs `0.72` HU rms (healthy) and
`0.58` vs `0.99` (diseased); the exponential's fitted far fields (`-98.6 / -128.1` HU) are
extrapolations below every observed layer, where the Gaussian's are a nearly common, observed-range
`-88.2 / -89.0` HU; and the diseased exponential `τ = 47.5` mm is `2.4×` the measurement window —
within the window it has degenerated into a straight line.

## §4. Forward prediction at the measurement points

Let `j(i)` be the grid index nearest `d_i`. The model's prediction of the *clinical* measurement is

$$\hat y_i \;=\; \big(W\,T\big)_{j(i)}$$

**Why forward.** Direct inversion of `W` amplifies the measurement noise in exactly the band the
blur removed: Van Cittert at 60 iterations produced `+7.1 / -10.0 / +7.6 / -6.3 / +8.5 / -8.7` HU
alternating every millimetre. Blurring forward and fitting three parameters has no such mode, and
the residual (§9) reports honestly whether three parameters were enough.

## §5. The structural fact — linear in `(A, B)`

Write `e_s` for the shape vector of the selected family — `e_s(r) = exp(-max(r,0)²/(2s²))`
(gauss) or `exp(-max(r,0)/s)` (exp). Both families are linear in `(A, B)`, so everything in
§5–§9 holds for either. Then `T = A\mathbf{1} + B e_s`, and because `W` is linear and
`W\mathbf{1} = \mathbf{1}` (§1),

$$W T \;=\; A\,W\mathbf{1} + B\,W e_s \;=\; A\,\mathbf{1} + B\,W e_s$$

Define the **only quantity that needs the expensive blur**:

$$u_i(s) \;\equiv\; \big(W e_s\big)_{j(i)}, \qquad i = 1 \dots 20$$

so that

$$\hat y_i \;=\; A + B\,u_i(s)$$

**Why this matters.** For fixed `s` the model is a straight line in `(A, B)`. The original code
searched all three on a grid — `51 × 71 × 80 = 289{,}680` blurs — and the diseased fit came back
pinned at `A = -110.0`, the *first* value of `A ∈ -110 : 1 : -60`. That is a boundary of the search
box, not a minimum. Solving `(A, B)` in closed form deletes both grids and the bug with them.

## §6. The objective

$$\chi^2(A,B,s) \;=\; \sum_{i=1}^{20} w_i \big(A + B\,u_i(s) - y_i\big)^2, \qquad w_i = \frac{1}{s_i^{\,2}}$$

**Why `1/s²`.** Inverse-variance weighting on the standard error of the cohort mean — the layers the
published figure pins down tightest pull hardest. See A6 for what this does *not* mean.

## §7. Normal equations

Set `∂χ²/∂A = 0` and `∂χ²/∂B = 0`. With the five weighted sums

$$S_0 = \sum_i w_i, \quad S_u = \sum_i w_i u_i, \quad S_{uu} = \sum_i w_i u_i^2, \quad S_y = \sum_i w_i y_i, \quad S_{uy} = \sum_i w_i u_i y_i$$

the stationarity conditions are a `2 × 2` linear system:

$$\begin{pmatrix} S_0 & S_u \\ S_u & S_{uu} \end{pmatrix} \begin{pmatrix} A \\ B \end{pmatrix} \;=\; \begin{pmatrix} S_y \\ S_{uy} \end{pmatrix}$$

## §8. Closed form

$$\Delta \;=\; S_0 S_{uu} - S_u^{\,2}$$

$$A(s) \;=\; \frac{S_{uu}\,S_y - S_u\,S_{uy}}{\Delta}, \qquad B(s) \;=\; \frac{S_0\,S_{uy} - S_u\,S_y}{\Delta}$$

`Δ` is a weighted variance of `u` and vanishes only if `u` is constant across the 20 layers, i.e.
if that `s` carries no shape at all. The script skips such an `s` explicitly rather than dividing by
zero and letting a `NaN` fail the `<` comparison silently.

## §9. The scale by one-dimensional scan, with a boundary guard

$$\hat s \;=\; \arg\min_{s \,\in\, G} \; \chi^2\big(A(s),\,B(s),\,s\big), \qquad
G_{\mathrm{gauss}} = \{0.25,\,0.5,\,\dots,\,80.0\}, \quad G_{\mathrm{exp}} = \{0.5,\,1.0,\,\dots,\,120.0\}$$

then **assert** `ŝ` strictly interior to `G`. A fit sitting on either end of the grid is a boundary
solution and must not reach the phantom silently — that is precisely how the old `A = -110.0` hid.

Fitted values (at `σ̂ = 1.000` mm), **selected Gaussian**:
healthy `(A, B, s) = (-88.2, 12.6, 7.75)`, `χ² = 1.82`; diseased `(-89.0, 19.4, 9.00)`,
`χ² = 3.55`. Exponential reference: healthy `(-98.6, 25.0, 22.50)`, `χ² = 4.37`; diseased
`(-128.1, 61.0, 47.50)`, `χ² = 11.69`. *(Earlier revisions of this file quoted the exponential at
`σ̂ = 1.05` mm — healthy identical, diseased `τ` one grid step lower at `47.00`; the shift is the
refreshed `pcat_radial_profile.csv` behind §2, not a change to the fit.)* `fit_tissue` returns the
raw `χ²_min`; the caller decides what to report.

**Goodness of fit is reported as the residual standard deviation, not reduced chi-square:**

$$s_{\mathrm{res}} \;=\; \sqrt{\frac{1}{\nu}\sum_i \big(y_i - T(d_i)\big)^2}, \qquad \nu = N - p = 17$$

giving `0.47` HU (healthy) and `0.58` HU (diseased) for the Gaussian, against `0.72` and `0.99` HU
for the exponential reference. By region of the curve (unweighted rms, HU):

| band | gauss healthy | exp healthy | gauss diseased | exp diseased |
|---|---|---|---|---|
| plateau `1–5` mm | **0.74** | 1.02 | **0.85** | 1.22 |
| mid `6–14` mm | **0.22** | 0.61 | **0.36** | 0.75 |
| tail `15–20` mm | 0.31 | **0.18** | **0.39** | 0.84 |

The Gaussian wins every band except the healthy tail (`0.31` vs `0.18` HU — both far under that
band's `s_i`). Why not `χ²_ν` — see §9a.

**Where the fit fails, and why it is not noise.** The largest residual in *both* arms is at the same
layer, `d = 2` mm: `+1.40` HU (healthy) and `+1.58` HU (diseased), which against that layer's
`s_i = 1.75` and `1.50` HU is `0.80` and `1.05` standard errors (the exponential deposited `0.91`
and `1.39` there). Both are inside the error bars, but the coincidence of the worst point is
structural, not statistical — it is **A2 being enforced**. The clinical curve is *non-monotone*
over `d = 2–4` mm:

| `d` (mm) | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| healthy HU | -75.37 | **-77.37** | -77.08 | **-76.67** | -77.62 |
| diseased HU | -69.21 | **-71.69** | -71.40 | -71.45 | -71.86 |

HU *rises* from `d = 2` to `d = 4` (healthy) and from `d = 2` to `d = 3` (diseased). A monotone
profile — either family; the centred Gaussian is monotone for `r ≥ 0` — cannot produce a local
minimum, so the fit necessarily cuts across it and the residual is deposited at `d = 2`. A
Gaussian *shifted* to a centre `r₀ > 0` could chase the bump, but that breaks A2 outright, and the
bump is `~1` HU on a cohort mean whose per-patient spread is `10–18` HU (A6). Two consequences:

- The near-wall layers are where the model is least trustworthy — and they are also where the
  prior is pulled furthest from the clinical answer (§16), for the same reason: both scale with
  `ΔH = H_i - y_i`.
- Whether the bump is real physiology or digitization is not decidable from these data. It is
  `~1` HU on a cohort mean whose per-patient spread is `10–18` HU (A6). Treating it as signal would
  require a fourth parameter that twenty correlated points cannot support.

### §9a. Why the diagonal reduced chi-square is not quotable here

`χ²_ν` computes to `0.107` (healthy) and `0.209` (diseased) for the selected Gaussian — `0.256`
and `0.687` for the exponential reference. All are far below 1, which normally means the error
bars are too large. Three hypotheses were tested (numerically under the exponential model; the
argument is about the *data's* correlation structure and the free offset `A`, which both families
share, so the conclusion transfers). Only the third survives.

**H1 — the stated `s_i` are too large; use the digitization precision instead.** Rejected, and the
sign is backwards. The digitization precision (`±0.25` HU, §15) is the error in *reading the bar off
the figure*; it adds in quadrature to the statistical error rather than replacing it, so the honest
`s_i` is *larger*, and `χ²_ν` would fall further. Forcing `s_i = 0.25` HU uniformly gives
`χ²_ν = 7.81 / 14.82` and drags `τ` from `22.5 → 29.5` mm and `47.0 → 98.0` mm. A `98` mm decay
length on a `20` mm profile is a straight line — the fit has stopped meaning anything.

**H2 — the `0.25` HU quantization biased `s_i` upward.** Too small by an order of magnitude. Even if
*every* `s_i` were the full `0.125` HU too large, `χ²_ν` moves only `0.256 → 0.319` and
`0.687 → 0.867`.

**H3 — the layer errors are correlated, and the model's offset `A` absorbs the common mode.**
This is the explanation. All twenty layers are means over the *same* cohort, measured through the
*same* point spread, so their errors are strongly correlated across `d`. But `A` is a free additive
offset: it slides to swallow any common-mode error outright, so that component contributes almost
nothing to the residual while its variance is still sitting in the `1/s_i^2` denominator. A diagonal
`χ²` is then systematically too small — the error bars are correct, the diagonal weighting is not.

**The discriminating test.** H3 predicts the two arms need *different* corrections, because their
correlated fractions differ; any global misreading of the published bars must scale both arms
identically. The scale factor `k` making `χ²_ν = 1` (a uniform rescale leaves the fit untouched) is
`k = sqrt(χ²_ν)`:

| arm | `χ²_ν` | `k` for `χ²_ν = 1` | `s_i` range implied | `χ²_ν` if bars were 95 % CI (`s/1.96`) |
|---|---|---|---|---|
| healthy | 0.256 | 0.506 | `0.51 – 0.89` HU | 0.985 |
| diseased | 0.687 | 0.829 | `0.83 – 1.24` HU | 2.638 |

The 95 % CI hypothesis lands healthy almost exactly on 1 and simultaneously pushes diseased to 2.6 —
it repairs one arm by breaking the other, so it is not a global misreading. Needing `2.0×` on one arm
and `1.2×` on the other is the signature H3 predicts.

**Independent confirmation.** The second-difference estimator is model-free — any smooth trend
cancels, and for independent noise `var(y_{i-1} - 2y_i + y_{i+1}) = 6\sigma^2`:

$$\hat\sigma_{\text{indep}} \;=\; \sqrt{\tfrac{1}{6}\,\overline{\big(y_{i-1} - 2y_i + y_{i+1}\big)^2}}$$

It returns `0.31` HU (healthy) and `0.36` HU (diseased) against a stored `s_i` median of `1.25` HU.
So the layer-to-layer *independent* noise is roughly a quarter of the stated per-layer standard error
of the mean: **most of `s_i` is common mode**, exactly as H3 requires.

**Consequence.** Keep `s_i` as it stands — it is a correct per-layer standard error of the mean and
the right relative weight. Do not quote `χ²_ν`. Report `s_res` in HU, which makes no independence
assumption. Quoting `χ²_ν = 0.26` in a paper invites a reviewer question whose real answer is
"the layers are not independent", not "the fit is too good".

The script also asserts the defining property of the solution — that the weighted residual is
orthogonal to both columns of the design matrix:

$$\sum_i w_i\big(A + Bu_i - y_i\big) = 0, \qquad \sum_i w_i u_i \big(A + Bu_i - y_i\big) = 0$$

which is what §7 says and is the check that the algebra in §8 was transcribed correctly.

## §10. Tissue HU per layer

$$H_i \;=\; T(d_i)$$

with `T` the selected family of §3 at the fitted `(A, B, s)`.

## §11. How much did the blur actually do?

For a smooth `f`, a normalised Gaussian of width `σ` acts to second order as

$$ (Wf)(r) \;\approx\; f(r) + \tfrac{1}{2}\sigma^2 f''(r) $$

For the selected Gaussian profile, `f'' = (B/s^2)\,(r^2/s^2 - 1)\,e^{-r^2/(2s^2)}`, whose largest
magnitude on `r ≥ 0` is `B/s²` at `r = 0`, so the blur's effect on the prediction is bounded by

$$\big|\hat y - T\big| \;\lesssim\; \frac{\sigma^2}{2s^2}\,B$$

The scale-free factor is `σ²/(2s²)`. At `σ̂ = 1.000` mm this is `1/(2 × 7.75²) = 0.0083`
(**0.83 %**, healthy) and `1/(2 × 9.00²) = 0.0062` (**0.62 %**, diseased) — roughly `7×` the
exponential's `σ²/(2τ²) = 0.11 %`, because the Gaussian's curvature is concentrated at the scale
`s < τ`. The bound in HU is `0.0083 × 12.6 = 0.10` HU and `0.0062 × 19.4 = 0.12` HU.

**Consequences, verified numerically** by re-running the whole fit at `σ ∈ {0.45, 0.75, 1.05}` mm
(the script prints this sensitivity block on every run):

1. The recovered tissue HU moves by at most **`0.187` HU** (healthy) and **`0.069` HU** (diseased)
   across the full `σ` range — of which part is the `0.25` mm grid quantization of `ŝ` (healthy
   hops `7.75 → 8.00` mm). That is within `2×` of the `0.10–0.12` HU bound above, and remains far
   below the layer `s_i` (`1.0–1.75` HU) and the fit residual (`0.47–0.58` HU rms). **`σ̂` is still
   effectively inert**, so the σ̂ ↔ profile circular dependency (§2 reads a previous acquisition's
   radial profile) still does not need iterating — but note the margin is `~10×` now, not `~50×`;
   re-check this section if the fitted `s` ever drops below `~3` mm.
2. Since the forward blur changes the model by `≲ 0.1` HU while the clinical-to-tissue difference
   reaches `1.6` HU, **the deliverable of this step is still the three-parameter smoothing, not the
   deconvolution.** What it removes is the clinical curve's non-monotone wiggle at `d = 2–5` mm —
   which sits inside the standard error of the mean, and far inside the per-patient spread (A6).

The Taylor bound fails only at `r = 0`, where `max(r,0)` puts a kink in `T` (for the Gaussian a
kink in curvature only — the slope is already zero there, one more reason the near-wall behaviour
is tamer than the exponential's).

## §12. HU is exactly barycentric

By A4, `μ_mix = f_w μ_w + f_l μ_l + f_p μ_p`, and `HU = 1000(μ - μ_w)/μ_w` with `HU_w = 0`:

$$H \;=\; f_w\,\mathrm{HU}_w + f_l\,\mathrm{HU}_l + f_p\,\mathrm{HU}_p \;=\; f_l\,\mathrm{HU}_l + f_p\,\mathrm{HU}_p$$

$$f_w + f_l + f_p = 1$$

**One equation, two free fractions.** A single energy fixes a *line segment* in the composition
triangle, not a point. This is the whole reason a closure is needed.

The prior-free bound on protein follows by setting `f_w = 0`:

$$f_p^{\max} \;=\; \frac{H - \mathrm{HU}_l}{\mathrm{HU}_p - \mathrm{HU}_l}$$

## §13. Closure by the adipose prior, applied to the tissue HU

The missing degree of freedom is supplied by the measured Woodard-1986 adipose cloud. Let
`{(f_w, f_l, f_p)^(k)}` be `K = 200,000` draws from it (stratified sampler, seed `20260727`), each
with its own barycentric HU from §12:

$$\mathrm{HU}^{(k)} \;=\; f_l^{(k)}\,\mathrm{HU}_l \;+\; f_p^{(k)}\,\mathrm{HU}_p$$

Importance-weight the cloud by a Gaussian likelihood centred on the **tissue** HU `H_i`, with that
layer's own standard error of the mean as the width:

$$w^{(k)} \;\propto\; \exp\!\left[-\tfrac{1}{2}\left(\frac{\mathrm{HU}^{(k)} - H_i}{s_i}\right)^{\!2}\right], \qquad \sum_k w^{(k)} = 1$$

$$\boxed{\;\big(f_w,\, f_l,\, f_p\big)_i \;=\; \sum_k w^{(k)}\,\big(f_w,\, f_l,\, f_p\big)^{(k)}\;}$$

The effective sample size

$$\mathrm{ESS}_i \;=\; \Big(\sum_k \big(w^{(k)}\big)^2\Big)^{-1}$$

is printed per layer: `19{,}000 – 34{,}000` of the `200{,}000` draws, so the posterior is well
resolved and is not riding on a handful of samples.

**This is the only place a composition is ever computed.** There is no algebraic HU-to-fractions
inversion left in the pipeline, and no closure parameter to freeze.

## §14. What can still be checked by hand

The posterior mean is not a hand calculation, but two things about it are.

**(a) HU consistency.** A weighted mean of compositions need *not* carry the HU it was weighted
toward — the cloud is asymmetric about the likelihood centre. Take healthy `d = 1` mm, where §10
gives

$$H \;=\; -98.638 + 24.989\,e^{-1/22.5} \;=\; -98.638 + 24.989 \times 0.956529 \;=\; -74.736$$

and the delivered row is `healthy,1,0.2425,0.7319,0.0256`. Its own barycentric HU is

$$0.7319 \times (-111.695) \;+\; 0.0256 \times 270.583 \;=\; -81.750 + 6.927 \;=\; -74.823$$

so it sits `0.087` HU off its own isoline. The script reports the worst case over all forty rows:
**`0.148` HU**. That is the honest size of the posterior-mean artifact, and it is measured, not
assumed away.

**(b) The physical ceiling.** From §12, `f_p` cannot exceed

$$f_p^{\max} \;=\; \frac{H - \mathrm{HU}_l}{\mathrm{HU}_p - \mathrm{HU}_l} \;=\; \frac{-74.736 + 111.695}{382.278} \;=\; \frac{36.959}{382.278} \;=\; 0.0967$$

The delivered `f_p = 0.0256` is `26 %` of that prior-free bound — comfortably interior, which is what
you want: the prior is choosing a point, not being clipped by the simplex wall.

## §15. What `s_i` actually is

`s_i` is **the half-length of the error bar drawn on the published Oxford figure, read off by eye**.
It lives in `wl-noise-aware-mmd/data/oxford_fai_gradient.csv`, columns
`healthy_hu_standard_error_of_the_mean` and `diseased_hu_standard_error_of_the_mean`, whose header
records the method verbatim:

> per-layer standard error of the mean, digitized visually from the published figure's error bars
> (quantized to 0.25 HU; digitization precision ~ +-0.25 HU per cap)

Three facts follow, all of which matter downstream:

1. **It is a standard error of the mean, not a standard deviation.** The mean is over a cohort of
   more than 100 patients (A6). The per-patient standard deviation is `s_i · sqrt(N_patients)`, of
   order `10–18` HU — an order of magnitude above every correction this file computes.
2. **It is quantized to `0.25` HU, so it takes only four distinct values**: `1.00, 1.25, 1.50, 1.75`
   (healthy) and `1.00, 1.25, 1.50` (diseased). It is a four-level staircase across the twenty
   layers, not twenty independent uncertainty estimates. Treat the *shape* of `s_i` versus `d` as
   indicative, not measured.
3. **The `±0.25` HU digitization precision is a separate quantity** — how accurately the bar was
   read, not how uncertain the underlying number is. It adds in quadrature to `s_i`; it does not
   replace it. §9a/H1 is the worked consequence of confusing the two.

`s_i` enters the algorithm in exactly one place: the weights `w_i = 1/s_i^2` of §6. Because a
*uniform* rescaling of all `s_i` leaves the weights' ratios unchanged, it does not move the fitted
`(A, B, τ)` at all — only the reported `χ²`. Only the *relative* profile of `s_i` across layers has
any effect on the phantom.

## §16. Where this file sits — the pipeline in full

The order is **not** "fit HU, then look up the composition". It cannot be: §12 shows a single
120 kVp measurement leaves one degree of freedom open, so HU alone never determines a composition.
Something must supply it. But the fit itself lives entirely in HU space and never touches a
composition — so the fit goes **first**, and the prior is applied **once**, to the HU we believe:

    1.  chi-square fit of the selected profile (§3; Gaussian by default,
        exponential kept as the reference) to the CLINICAL HU    [this file, §3-§10]
             -->  tissue HU  H_i        <-- pure HU space, no composition anywhere

    2.  Woodard-1986 adipose prior, importance-weighted at H_i  [this file, §13]
             -->  (f_w, f_l, f_p) per layer
             -->  oxford_deconvolved_composition.csv

Two steps, one prior evaluation, no closure parameter. A composition is computed exactly once, in
the tissue domain, and nothing is ever transported between domains.

**What the assumptions now are.** Only two do real work, and both are physical statements about
tissue:

- **A2** — the tissue-domain gradient is smooth and monotone, a diffusion-like lipid gradient away
  from the vessel. This is what makes three parameters enough.
- **A5** — adipose composition at a given HU is distributed as the measured Woodard-1986 cloud.
  This is what closes the missing degree of freedom.

No third assumption is doing quiet work.

**Reproducibility note.** Revisions of this script before 2026-07-29 computed the composition in the
clinical domain and carried a ratio across to the tissue domain. Any `oxford_deconvolved_composition.csv`
from before that date differs from the current one by up to `0.267` pp (healthy) and `0.613` pp
(diseased), both at `d = 2` mm, converging to under `0.1` pp beyond `d ≈ 5` mm. The difference scales
with `ΔH = H_i - y_i`, so it is largest exactly where the monotone model cuts across the clinical
curve's non-monotone bump (§9).

**Cost of the reorder.** `pcat/pcat_deconv_design.jl` now `include`s the adipose sampler from
`wl-noise-aware-mmd/src/` — the sampler's canonical home, included rather than copied, so exactly one
implementation of it continues to exist. In exchange the script **no longer reads the SMB share at
all**: its inputs are now the local `oxford_fai_gradient.csv` and this repository's own
`pcat_radial_profile.csv`.

### §16a. The geometry, in `(f_w, f_p)`

Work in `(f_w, f_p)` — an affine image of the composition triangle, with `f_l` recovered from
closure, so straight lines stay straight. The HU constraint of §12 becomes

$$f_w \;=\; 1 + \frac{H}{111.695} \;-\; 3.42256\,f_p$$

a segment from `(1 + H/111.695, 0)` to `(0, f_p_max)`. Every point on it reproduces `H` exactly;
that segment **is** the degree of freedom a single energy leaves open. The prior is a density over
the same plane, and §13 returns its mean under a likelihood concentrated on the segment — a point
pulled toward wherever the adipose cloud is thickest, not a point picked by a geometric rule.

The origin `(f_w, f_p) = (0, 0)` is the pure-lipid vertex, which is why a constant-ratio rule would
be a ray from it. Nothing in the current pipeline uses such a ray.

## §17. Provenance

This procedure is **not** taken from a published method. It is a design step written for this
phantom: the parametric-forward-model-instead-of-inverse-filter idea is standard practice in
ill-posed inversion, but the specific three-parameter profile (A2) and the self-consistency
criterion of §0 are local choices made in `pcat/pcat_deconv_design.jl`.

**Model revision 2026-08-07.** The selected profile family changed from the exponential decay to
the Gaussian (§3), on the measured grounds in §3/§9: the exponential cannot produce the observed
near-wall plateau (its slope is maximal at `r = 0`) and its diseased decay length sat at `2.4×`
the measurement window. Any `oxford_deconvolved_composition.csv` or downstream acquisition from
before that date carries the exponential-derived truth; the exponential remains available as
`PCAT_PROFILE_MODEL=exp`, and the pre-swap artifacts are archived in
`pcat/pcat_ct/archive_exp_20260807/`.

The *inputs* have sources — the clinical FAI gradient is Oxford-style perivascular HU versus
distance, the endpoints come from NIST triglyceride and Woodard & White 1986 protein, and the
adipose prior (A5) is the digitised Woodard 1986 Fig. 1 distribution, sampled by
`wl-noise-aware-mmd/src/wlp_adipose_sampler.jl`. The *inversion procedure in this file* has no
citation, and should not be given one.
