# Designing the smoothness penalty from the truth's continuity class

**TL;DR.** The truth is a smooth radial ramp. Every *first-order* penalty (Huber-TV, quadratic
gradient) puts the ramp itself in the penalized set — the true gradient (`1.6e-3`/px) sits `170×`
below the per-pixel noise difference (`0.28`), so no knee or λ can separate them by magnitude, and
suppressing noise necessarily shrinks the ramp. The fix is structural, not a λ: choose a penalty
whose **null space contains the truth's local model**. Second-order penalties (null space = affine
functions ⊇ ramps) get this for free; the radial-coordinate loss (§6) encodes the actual physics
`f(x) ≈ g(d(x))` and is the strongest — and most opinionated — option.

## Known

- Truth: composition is a smooth function of wall distance `d` (Gaussian profile since 2026-08-07);
  in fraction units, `f_l` spans `0.74 → 0.82` over 19 mm.
- Per-voxel noise on the raw decode: `σ_fl ≈ 0.196`, `σ_fp ≈ 0.046` (math doc worked point).
- Recon grid: 0.352 mm/px in-plane, 1 mm slices; decode + penalty run 2-D per slice.
- Genuine edges exist (fat|muscle, `Δf_l ~ 0.7` over 1–3 px) but the scored ROI erodes them away;
  the shipped reader is coupled Huber-TV, `λ = 12.12`, `ε = 0.04`, 25 Jacobi sweeps.
- Measured 2026-08-07 ([[project_pcat_penalty_l2_verdict]]): shell-mean accuracy is blind to the
  first-order penalty family; erode-0 error is boundary partial-volume that no smoothing repairs.

## Want

A penalty (or loss) that reproduces the *continuous region* — suppress noise hard **without**
flattening the true radial gradient — judged per-voxel and on radial-profile fidelity, never by
smoothness ([[feedback_no_cosmetic_metric_gaming]]).

## §1. The measured scales (fraction units, per pixel)

| quantity | first difference | second difference |
|---|---|---|
| truth (radial ramp/curvature) | `1.6e-3` | `1.8e-4` |
| noise (`σ_fl = 0.196`) | `√2·σ = 0.277` | `√6·σ = 0.480` |
| truth : noise | **1 : 170** | **1 : 2700** |
| fat\|muscle edge | `~0.7` | `~0.7` (flanking pair) |

Truth per-px gradient: `0.085 fraction / 19 mm × 0.352 mm`. Truth curvature: `B_f/s² ≈
0.085/7.75² per mm² × 0.352²`. Noise differences from independence (TV correlates neighbours, so
these are raw-decode numbers — the *input* the penalty sees on sweep 1).

## §2. Why every first-order penalty fails the same way

A first-order penalty charges `Σ φ(|∇f|)`. The truth's gradient is 170× below the noise's, so the
distribution of `|∇f|` over a smooth region is *entirely* noise — the penalty cannot see the ramp
in any single difference; what makes the ramp real is **coherence** (thousands of aligned tiny
steps), and a per-difference penalty is blind to coherence by construction:

- **Huber-TV (L1 branch)**: gradient-sparse prior ⇒ piecewise-constant reconstructions —
  staircasing deposits the ramp into a few jumps.
- **Quadratic gradient (L2)**: Euler–Lagrange `(W + λL)f = Wf₀` shrinks EVERY Fourier mode of the
  gradient toward zero — the ramp is shrunk by the same factor as noise at DC-adjacent modes.
- Both leave only constants unpenalized: `null(∇) = {const}`. The truth is not constant.

The half-quadratic weight is `c = λ·φ′(g)/g` — Huber `c = λ/max(g,ε)`, quadratic `c = λ` — which
is why all first-order variants live in one kernel ([wlp_tv.jl](../pcat/wlp_tv.jl)).

## §3. The design principle

> **Put the truth's local model inside the penalty's null space; spend λ only on what the truth
> cannot be.**

Locally the truth is affine (`curvature 1.8e-4 ≈ 0`). Penalize *second* differences and the ramp
is free: `null(D²) = {affine}`. The truth:noise separation *improves* from 1:170 to 1:2700 — and
now the penalty hits noise `2700×` harder than truth instead of hitting both.

## §4. The families

| penalty | prior class | null space | solver in this codebase | edges |
|---|---|---|---|---|
| Huber-TV (shipped) | piecewise constant | constants | Jacobi half-quadratic, 25 sweeps | kept (moot: eroded) |
| quadratic gradient `:l2` | smooth (H¹) | constants | same kernel, `c = λ` (exact linear) | blurred |
| **`:tv2`** — Huber on `D²f` | **piecewise affine** | **affine** | same kernel, 2nd-difference cliques, damped Jacobi (ω = 0.6; bare 4th-order Jacobi diverges) | curvature-sparse ⇒ kinks allowed |
| **`:l2_2nd`** — quadratic `D²` (thin-plate-like) | C² smooth | affine | same, `c = λ` constant | blurred curvature |
| TGV² (Bredies et al.) | piecewise smooth | affine | NOT this kernel — primal-dual + auxiliary field `v` | kept |
| radial-coordinate loss (§6) | smooth function of `d` + voxel deviations | `{f = g(d), g smooth}` | alternating closed forms | n/a (uses geometry) |

`:tv2` is the poor-man's TGV: same null space, no auxiliary field, fits the existing Jacobi
machinery. TGV additionally keeps sharp edges while being affine-friendly — worth the machinery
only if the un-eroded boundary ever becomes a deliverable.

## §5. Measured (this repo, Gaussian-truth acquisition)

Sweep: `pcat/pcat_penalty_sweep.jl` → `pcat_ct/pcat_penalty_sweep.{csv,png}`; oracle λ per family
on per-voxel RMSE vs truth over gt-labelled fat (erode 0 objective; erode 8 recorded).
Radial-coordinate loss: `pcat/pcat_radial_loss_check.jl` (prints both tables on every run).

**Radial-coordinate loss (§6), lipid per-voxel RMSE (fraction):**

| estimator | erode 0 | erode 8 | lipid shell-mean shift vs raw |
|---|---|---|---|
| raw decode (μ = 0) | 0.254 | 0.183 | — |
| g from ALL voxels, μ = 300 | 0.098 | 0.082 | 3.5 pp |
| **g from erode-8 interior, μ = 300** | **0.043** | **0.027** | 34.6 pp (toward the interior law) |

Two measured corrections to the naive story:
1. "Shell means unchanged" is FALSE — g is a *weighted* bin mean and within-bin `f⁰` correlates
   with `w` (the poly2 Jacobian varies with HU), so large μ drags the unweighted ROI mean by
   ~3.5 pp even with all-voxel g.
2. g estimated from all voxels inherits the raw decode's boundary partial-volume bias
   (`mean |g − truth| = 9.7 pp` lipid, max 23 pp at the contaminated small-d bins). Estimating g
   **from the eroded interior only** (blend still applied everywhere) drops the floor to 3.8 pp
   and collapses the interior RMSE to 0.027 — 3× below the best spatial penalty. The residual max
   (15.8 pp) sits in bins the erosion starves (diseased shells 19–20 fall back to all-voxel means;
   shells 1–2 are thin) — the same regions the 20-layer statistics already exclude.

The 0.027 number is an ORACLE for this phantom: the truth here is exactly a function of
`(group, d)`, so the estimator's null space contains it exactly. Clinically the deviation from the
radial law is the signal (§6 caveat) — the honest deployed form reports `f − g(d)` or fits g per
sector, and this table is the upper bound smoothing can reach.

**Spatial penalty families** (sweep on the Gaussian-truth acquisition; per-voxel RMSE, lipid):

| family | best λ (erode-0 objective) | erode 0 | erode 8 | shape of RMSE(λ) | converged? |
|---|---|---|---|---|---|
| Huber-TV @ 25 iters (deployment) | monotone → 750 | 0.204 | 0.075 | no interior optimum | NO (dmax ~1 at large λ) |
| quadratic gradient `:l2` | **75 (interior optimum)** | 0.211 | 0.096 | **U-shaped — turns back up** | yes (1e-9) |
| `:tv2` (Huber `D²`) | plateau ≥ 3×10³ | 0.200 | 0.082 | monotone, saturates | dmax 2.7e-3 |
| `:l2_2nd` (quadratic `D²`) | plateau ≥ 10⁴ | 0.204 | 0.082 | monotone, saturates | dmax 2.1e-3 |

Three structural facts the table shows:
1. **First-order `:l2` has an interior optimum BECAUSE it shrinks the ramp** — past λ ≈ 100 the
   true gradient flattens and RMSE rises. The second-order families **never turn back up**: their
   λ→∞ limit is a weighted affine fit, and the ramp is in the null space. The U-vs-saturation
   shapes in `pcat_ct/pcat_penalty_sweep.png` are §3 made visible.
2. **`:tv2` ≈ `:l2_2nd` to three digits** — the completeness critic's prediction confirmed: with
   curvature SNR ~10⁻³ and edges eroded, the L1 machinery has nothing to act on. Ship the cheap
   quadratic member if any spatial second-order penalty is wanted.
3. **Every spatial penalty saturates at the same ceiling** (erode-8 lipid 0.075–0.082; erode-0
   ~0.20) — an order above the radial-coordinate loss (0.027 / 0.043). The ceiling is structural:
   a local 2-D stencil cannot pool the ~10⁴ voxels per distance bin that the radial coordinate
   pools by construction.

## §6. The structural option — the loss the physics actually implies

The phantom (and the FAI construct itself) says composition is a function of wall distance. Encode
exactly that:

```
L(f, g) = Σ_v w_v (f_v − f⁰_v)²  +  μ Σ_v (f_v − g(d_v))²  +  ν ∫ g″(d)² dd
```

- `f⁰` = raw decode, `w = 1/σ_f²` (unchanged); `d_v` = distance map (phantom: exact; clinical:
  distance from the segmented wall — already computed for FAI).
- Jointly convex; alternating minimization is two closed forms:
  `g | f` = 1-D weighted **cubic smoothing spline** in `d` (hundreds of thousands of voxels bin
  into 20 mm — `g` is estimated at negligible variance), then
  `f | g` = per-voxel blend `f_v = (w_v f⁰_v + μ g(d_v)) / (w_v + μ)`.
- `μ` interpolates raw decode (`μ=0`) → pure radial law (`μ→∞`). The truth of THIS phantom is in
  the null space at any `μ`.
- **The honesty caveat**: clinically, radial symmetry is exactly what FAI questions (azimuthal
  asymmetry is signal — [[project_pcat_rca1_proximal_fai]]). Deployed form must keep the azimuthal
  degree of freedom: fit `g` per angular sector (≤8, [[feedback_no_gaussian_smoothing]] caps), or
  use `g(d)` only as the *shrinkage target*, reporting `f − g(d)` as the deliverable residual map.
  On the phantom it is the oracle upper bound for any smoothing-based reader.

## §7. Literature (citations verified by web search, 2026-08-07)

**The affine-null-space family (all leave a ramp unpenalized):**

- **TGV²** — Bredies, Kunisch & Pock, *Total Generalized Variation*, SIAM J. Imaging Sci.
  3(3):492–526, 2010. `TGV²_(α₀,α₁)(u) = min_w α₁∫|∇u − w| + α₀∫|E(w)|`; kernel = polynomials of
  degree < k (verbatim), 1-D charge = `α₁·|value jump| + α₀·|slope jump|` — ramps free, edges
  kept. The canonical published test is literally our geometry: Knoll, Bredies, Pock &
  Stollberger, Magn. Reson. Med. 65(2):480–491, 2011 (Fig. 1: TV staircases a noisy linear ramp,
  TGV² recovers it); CT instance with our exact objective form (weighted-L2 + penalty): Niu et
  al., Phys. Med. Biol. 59(12):2997–3017, 2014 (PWLS-TGV). Parameter practice: α₁ = 1, α₀/α₁ = 2
  (a length scale — the curvature↔edge crossover), tune only the overall strength.
- **ICTV** — Chambolle & Lions, Numer. Math. 76(2):167–188, 1997 §5: the original noisy-ramp
  demonstration (y = x + noise: TV staircases, first+second-order infimal convolution recovers);
  in ≥2-D constrains the auxiliary field curl-free where TGV relaxes it.
- **TV² / bounded Hessian** — Papafitsoros & Schönlieb, J. Math. Imaging Vis. 48:308–338, 2014
  (staircase eliminated; TV–TV² combination ~an order cheaper than TGV per their timing);
  Bergounioux & Piffet, Set-Valued Var. Anal. 18:277–306, 2010.
- **LLT fourth-order flow** — Lysaker, Lundervold & Tai, IEEE Trans. Image Process.
  12(12):1579–1590, 2003 — on MR images: smooth-region noise suppression without the blocky
  staircase of second-order PDE filters.
- **Hessian–Schatten norms** — Lefkimmiatis, Ward & Unser, IEEE Trans. Image Process.
  22(5):1873–1888, 2013 — beats TV by >0.5 dB across standard test images; on smooth content
  "TV … falls far behind even the two quadratic regularization techniques".
- **Quadratic Frobenius-Hessian (thin plate)** — Duchon 1977: reproduces affine exactly.
  ⚠️ **Avoid Laplacian-only quadratics**: `null(∫(Δu)²)` = ALL harmonic functions
  (infinite-dimensional — harmonic noise passes free), and L1-Laplacian (You–Kaveh 2000) speckles
  (Bredies & Holler, Inverse Problems 36:123001, 2020, Remark 3.33). Our `:tv2`/`:l2_2nd` use
  per-axis second differences (Frobenius-style), not the Laplacian — deliberately.

**The statistical view (the radial-coordinate loss is a recognized estimator):**

- Penalty `∫g″²` ⇔ cubic smoothing spline (Reinsch, Numer. Math. 10:177–183, 1967) ⇔ GP posterior
  mean under a twice-integrated-Wiener prior with improper flat affine part (Kimeldorf & Wahba,
  Ann. Math. Statist. 41:495–502, 1970; Wahba, JRSS-B 40:364–372, 1978) — the Bayesian answer to
  "which covariance = which penalty", with per-radius posterior bands for free.
- **Local-linear regression on r** — Fan, Ann. Statist. 21(1):196–216, 1993: best linear minimax
  efficiency on smooth truth, reproduces affine EXACTLY at any bandwidth; Fan & Gijbels 1996.
  With our curvature, the leading bias `(h²/2)g″` is negligible at any reasonable bandwidth.
- **Monotone shape constraints** — the only zero-bias regularizer on monotone truth: isotonic
  cone (Barlow et al. 1972; PAVA), but pooled-blocks output is piecewise constant — pair with a
  curvature penalty: Ramsay I-splines (Statist. Sci. 3:425–441, 1988) or SCAM (Pya & Wood, Stat.
  Comput. 25:543–559, 2015). Natural for the FAI profile, which is physically monotone.
- **Coordinate-guided imaging precedent** — kernel-method reconstruction (Wang & Qi, IEEE TMI
  34(1):61–71, 2015: image = Kα over anatomical/coordinate features, inside the solver); Bowsher
  neighborhoods (2004); guided filtering (He, Sun & Tang, IEEE TPAMI 35(6):1397–1409, 2013 —
  locally affine in the guide).

**Named as out of scope** (completeness critic): nonlocal/patch methods (NLM — Buades et al.
CVPR 2005; nonlocal H¹ — Gilboa & Osher, Multiscale Model. Simul. 7:1005–1028, 2008: iso-radius
annuli are massively self-similar, and the nonlocal-H¹ quadratic is a graph-Laplacian solve that
would fit this kernel) and plug-and-play learned priors (Venkatakrishnan et al., GlobalSIP 2013)
— excluded to stay convex, hand-tunable, and free of learned components, not because they would
not work.

**The critic's decision fact:** inside the eroded mask the per-pixel curvature signal-to-noise is
~10⁻³ and edges are geometrically removed, so the machinery distinguishing TGV / TV² / quadratic
Hessian — L1 sparsity and edge preservation — has nothing to act on; **all three collapse to the
same effective prior through the shared affine null space.** Predicted consequence: `:tv2` ≈
`:l2_2nd` here, and the cheap quadratic is the right member of the family to ship.

**20-layer shell means, `:l2_2nd` @ λ = 10⁴, 400 damped-Jacobi sweeps (n ≥ 200):**

| | CCC W/L/P | RMSE (pp) | bias (pp) |
|---|---|---|---|
| erode 8, `:l2_2nd` | 0.724/**0.800**/0.327 | 2.94/**2.62**/0.60 | −0.24/+0.57/−0.32 |
| erode 8, shipped Huber-TV | 0.727/0.792/0.278 | 2.97/2.71/0.54 | +0.74/−0.86/+0.11 |
| erode 0, `:l2_2nd` | 0.115/0.145/**0.720** | 11.17/11.06/0.32 | +11.01/−10.92/−0.09 |
| erode 0, shipped Huber-TV | 0.102/0.126/0.590 | 11.74/11.77/0.43 | +11.55/−11.62/+0.07 |

Never worse than shipped, mildly better everywhere, and λ-insensitive on the plateau (no tuning).
Erode 0 stays boundary-PVE-dominated — the penalty still cannot repair a forward-model bias.

## §8. Recommendation

1. **For the 20-layer deliverable** the shipped Huber-TV remains defensible — differences are
   ~0.01 CCC. If the spatial penalty is ever revisited, the replacement is **`:l2_2nd` at plateau
   λ (10⁴, ≥400 damped sweeps)**: null space ⊇ ramps so heavy smoothing is safe, exact linear
   problem, converged, no λ tuning, and it never lost at any mask in these measurements. `:tv2`
   and TGV buy nothing here (§5 fact 2) — TGV becomes worth its primal-dual machinery only if the
   un-eroded boundary ever becomes a deliverable (then it is the literature-standard choice, §7).
2. **For per-voxel map quality** the spatial-penalty ceiling (~0.08 lipid RMSE, erode 8) is
   structural; the radial-coordinate loss with **interior-estimated g** reaches 0.027 — on this
   phantom it is the oracle, because the truth is exactly radial. The deployable clinical form is
   per-sector g (≤8 sectors) or reporting the residual map `f − g(d)`, which preserves azimuthal
   signal — the quantity FAI actually asks about.
3. **The measurement itself can adopt §6's mathematics without touching the reader**: replacing
   per-shell means with a weighted local-linear (or monotone-spline) regression of the decoded
   fractions on continuous wall distance `d` removes the 1 mm shell staircase from the ANALYSIS,
   is minimax-optimal on smooth truth (Fan 1993), and needs no re-simulation — likely the highest
   value-per-line change in this document.
4. The d = 2 mm clinical dip is a profile-model question, not a loss-function one — measured
   unfittable by any unimodal profile (shifted-centre diagnostic in `pcat_deconv_design.jl`);
   it is ~1 HU on a cohort mean with 10–18 HU per-patient spread and stays unmodeled.
