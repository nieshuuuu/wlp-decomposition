# Why QRM-quality collapses on the PCAT phantom — boundary PVE, the chain bias, and the metric

The verdict (measured 2026-07-28 on the exponential-truth acquisition; the Gaussian-truth
acquisition of 2026-08-07 re-ran the same analysis with the verdict unchanged — e.g. erode-8
n ≥ 200 lipid CCC 0.768 → 0.792): the QRM→XCAT collapse is **(1) a nonlinear partial-volume
artifact confined to 2–3 mm of any material boundary, and (2) a range-limited metric.** The poly2
surface is not at fault, and neither is the energy pair. The fix is one argument —
`pcat_20layer.jl 8` (erode 8 recon px = 2.81 mm, replacing the erode-2 default at ≈ ±7 pp) —
which brings the no-erosion water/lipid bias of ≈ ±11.6 pp under 1 pp (shells ≥ 3, n ≥ 200
regime; full sweep below). This document is the math behind that verdict; the estimator that
later *superseded* erosion by cancelling the boundary instead is `pcat_profile_diff_math.md`.

---

## The core decomposition: the decode listens to the differential error

Write the two VMI errors as a common mode and a differential,
`c = (Δh_70 + Δh_150)/2`, `δ = Δh_150 − Δh_70`, where `Δh_E` is the measured-minus-true HU at
energy `E`, and let `f = (f_w, f_l, f_p)` be the water/lipid/protein volume fractions delivered
by the poly2 decode. First-order propagation through the poly2 gradients at the PVAT operating
point — `∂f/∂h_70 = (+0.0314, −0.0249, −0.0065)` and `∂f/∂h_150 = (−0.0330, +0.0234, +0.0096)`
per HU (w/l/p) — gives

$$\Delta f \;=\; g_c\, c + g_\delta\, \delta, \qquad g_c = \partial_{70}f + \partial_{150}f, \qquad g_\delta = \tfrac{1}{2}\big(\partial_{150}f - \partial_{70}f\big)$$

with the gain vectors evaluating to `g_c = (−0.0016, −0.0015, +0.0031)` and
`g_δ = (−0.032, +0.024, +0.008)` per HU (w/l/p).

Water and lipid pay ≈ 3.2 and 2.4 pp per HU of `δ` and essentially nothing for `c`: anything that
perturbs the two VMIs *unequally* by a few HU costs several pp. Every mechanism below is read
through this lever. **Exception — protein:** its common-mode gain (+0.0031/HU) is 1.9× water's
in magnitude, and protein's error is driven by `c` (a −6.5 HU level offset → −2.01 pp protein).

---

## The chain bias is an affine contrast compression — three routes agree

Per energy, the chain maps theoretical to measured HU affinely (r = 0.9997 / 0.9990, residual
standard deviation 0.83 / 1.28 HU):

$$h_{70}^{\mathrm{meas}} = 0.9754\, h_{70}^{\mathrm{th}} - 2.68, \qquad h_{150}^{\mathrm{meas}} = 0.9592\, h_{150}^{\mathrm{th}} + 0.60$$

At the PVAT operating point `(−76.9, −53.7)` HU the 1.6 % differential gain error predicts
`δ_chain = +3.58` HU. The measured deep-interior value (erode 12, PSF-free fat) is
`Δh_70 = −3.99`, `Δh_150 = −0.24`, i.e. `δ = +3.75` HU. And poly2's own baked-in differential
pre-correction — its "error" when fed *theoretical* HU, divided by its own gain — is `−3.65` HU.
Three independent routes agreeing to ≈ 0.1–0.2 HU.

The offset is **lipid-selective** — bulk adipose +2.70, PVAT shells +3.42, myocardium +0.08,
chamber blood −0.13 HU — exactly the signature of a water/iodine two-basis VMI failing to span a
lipid-rich, protein-poor material, largest at low keV. Corollaries:

- Feeding poly2 theoretical HU is the mistake, not the surface. The exact-physics linear decoder
  `f = G^{-1} h` — `h = (h_70, h_150)` the VMI pair, `G` the 2×2 matrix whose columns are the
  lipid `(−111.695, −81.213)` and protein `(+270.583, +290.098)` HU endpoints (water is the
  origin by the HU definition) — is exact at truth HU but **worse on real images** (+8.4 pp
  lipid vs poly2's −4.2 at erode 2), because it carries no chain correction — and erosion makes
  it *worse* (+8.4 → +10.5 pp).
- Blood/myocardium HU anchors are dead: those tissues carry no differential to anchor with.

---

## Boundary PVE is nonlinear, and it lives in the projection domain

The measured projection through source spectrum `S(E)` and linear attenuation `μ` along the
ray is

$$p \;=\; -\ln \int S(E)\, e^{-\int \mu\, dl}\, dE$$

so a ray crossing a fat/lung or fat/muscle boundary mixes **exponentials**, not `μ` values: the
spectral error is not any linear mixture of the two materials' HU, and no phantom material has
the `h_{150}/h_{70} ≈ 1.24` ratio the erosion-dependent HU change requires. A linear Gaussian
blur of the truth reproduces the common mode (r = 0.94 at 70 keV, 0.97 at 150) but gets `δ`'s
**sign** wrong — image-domain deconvolution is the wrong fix, in direction, not just magnitude.
Magnitudes through the lever: 1 % lung admixture = +0.6 pp lipid / −2.2 pp protein; 1 % cortical
bone = **−21 pp lipid**.

The length scale: the edge-spread FWHM measured across three high-contrast interfaces is
**1.00–1.12 mm in-plane** (σ ≈ 0.42–0.48 mm), identical at 70 and 150 keV (1.111 vs 1.112 mm at
fat|lung) because both VMIs are affine in the same two reconstructed basis images. But the fat
plateau does not recover until 2–3 mm from the boundary — **the artifact zone is 2–3× the FWHM**
(FBP ramp overshoot + the nonlinearity above), and that, not the PSF, is what erosion must clear.

---

## PVE and the chain bias cancel structurally — which flatters small erosion

At erode 2, `δ = +1.61` HU against the deep-interior +3.75: PVE pushes `δ` down, the chain pushes
it up, and both descend from the same acquisition chain (QRM's calibration differential offset is
+2.776 HU, PCAT's +3.4–3.6 HU), so ≈ 60 % cancels by construction. **Fixing either term alone
makes the result worse** — anchoring the HU without changing the decoder, or swapping the decoder
without anchoring the HU, both lose. Never read an erosion sweep without knowing which decoder
carries the chain.

---

## The erosion sweep is monotone; shells 1–2 are structurally unmeasurable

Shells ≥ 3, `n ≥ 200` voxels per region (exponential-truth acquisition):

| erode | depth | regions | `f_l` bias (pp) | RMSE (pp) | CCC lipid | `f_w` bias | CCC water | CCC protein |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.00 mm | 36 | −11.67 | 11.82 | 0.110 | +11.59 | 0.088 | 0.566 |
| 2 | 0.70 mm | 36 | −6.32 | 6.50 | 0.312 | +6.65 | 0.238 | 0.386 |
| 4 | 1.41 mm | 35 | −3.15 | 3.52 | 0.639 | +3.42 | 0.546 | 0.347 |
| 8 | 2.81 mm | 31 | **−0.90** | 2.76 | **0.760** | +0.78 | 0.692 | 0.238 |

Deeper erosion saturates rather than reverses — in the shipped script's own filtering regime
(different region counts: 40/36/30 at erode 2/8/12) the lipid bias runs −7.03 → −0.95 →
−0.27 pp with CCC 0.367 → 0.744 → 0.755. The same-region control (do not skip — erosion changes
the region set): scored on the identical 36 regions, erode 2 gives −6.51 pp / CCC 0.375 and
erode 8 gives −0.95 pp / 0.744, so the gain is erosion, not region selection. Restricted to the 24 regions with ≥ 500 surviving voxels: **−1.42 pp, RMSE 1.86 pp,
CCC 0.889, slope 1.157** — the honest best number.

Protein moves the *other* way (0.566 → 0.238) because its truth range is 1.64 pp and its error is
noise-dominated: more erosion = fewer voxels = more scatter. Protein is not a measurement here.

Shells 1–2 must be **dropped, not eroded**: erosion eats from the vessel wall outward as well as
from lung/myocardium inward, so healthy shell 1 keeps 110 of 2381 voxels (4.6 %) and still reads
−8.90 pp; shell 2 keeps 10.4 % / 7.7 %. Conversely the sparse outer diseased shells at erode 8
(n = 73–376) flip to +3.2…+6.1 pp — that is the standard error of the ROI mean, not a bias.
Deliverable rule: **erode 8, report shells ≥ 3, require n ≥ 500 per region (or publish the
standard error of the ROI mean alongside).** No smoothing family repairs the erode-0 boundary —
more smoothing of either penalty family makes it worse (`continuous_penalty_design.md`); the
boundary is a geometric problem, and, ultimately, a cancellation problem
(`pcat_profile_diff_math.md`).

---

## The metric's share: CCC is range-relative

Lin's concordance is

$$\mathrm{CCC} \;=\; \frac{1}{1 + \mathrm{MSE}/(2\sigma_{\mathrm{true}}^2)}$$

so the same physical error scores differently on a compressed truth range. The PCAT ROI truth
spread is `σ_true = (0.0306, 0.0356, 0.0051)` (w/l/p) against QRM's *held-out* spread
`(0.2462, 0.2409, 0.0893)` — **8.0× / 6.8× / 17.6× compressed**. QRM's own held-out RMSE
`(0.0275, 0.0236, 0.0068)` re-scored on the PCAT range gives CCC **0.712 / 0.820 / 0.526**;
removing PCAT's single constant bias and re-scoring directly gives 0.754 / 0.803 / 0.604 — two
routes agreeing to 0.04–0.08 CCC. Splitting the CCC gap at that bias-removed intermediate:
**metric 38.6 / 35.2 / 96.9 %, physics 61.4 / 64.8 / 3.1 %** (w/l/p). Range-free, water and
lipid are genuinely ≈ 2.4–2.7× worse than QRM in ROI-mean RMSE; protein is *better* in absolute
pp — but that 0.59 pp is a **rectification, not a measurement**: 50.9 % of ROI voxels decode
`f_p < 0` and the simplex wall injects +3.78 pp; unclamped, protein RMSE is 4.27 pp (6.3× QRM)
and CCC 0.062. On the honest quantity protein is ~100 % physics.

Also on record, dead ends measured so they stay dead: noise-curvature/Jensen bias −0.20 pp
(closed form −0.033 pp), heavy tails −0.03 pp; PCAT recon noise σ_70 = 10.46, σ_150 = 3.77 HU
with inter-energy noise correlation ρ = 0.574, vs QRM's 9.71 / 2.27 / 0.785 — not a blow-up; and **changing the VMI energy pair buys
exactly zero**: both cached VMIs are affine in the same two basis images (round-trip
2.3×10⁻¹³ HU), so every pair spans the same 2-D space and `cond(G) = 16.86` is a coordinate
statement, not a physical amplifier. One practical note: the HU gate `[−300, 250]` on the poly2
map is load-bearing — 64 of 179,746 voxels (0.036 %) would otherwise move the ROI-mean lipid by
3.2 pp (a −2080 HU FBP artifact voxel decodes to `f_l ≈ +90`).

---

## What remains after erode 8

The residual over-steep gradient (pooled slope 1.512 in `f_l`) is not uniform — it is the sparse,
lung-adjacent diseased vessels (diseased-only slope 2.038 vs healthy 1.374; healthy shells 3–15:
1.102). In the well-populated core (n ≥ 500) the radial HU gradient is recovered to 10 %
(−0.858 vs −0.738 HU/mm, ratio 1.163) and CCC reaches 0.889 — above the 0.820 QRM-quality
ceiling. Counting statistics are not the limit (standard error of the ROI-mean `f_l` is 0.0058,
17 % of the truth spread; the statistics-only CCC floor would be 0.985), but the per-voxel
standard deviation of `f_l` is 0.225 — the map is quantitative at ROI level only. The principled
next step named here — a PVE-aware forward model in the projection domain — was then answered
from the other side: cancel the boundary instead of modelling it (`pcat_profile_diff_math.md`).

---

## The FAI construct on the segment it is defined on (proximal RCA)

Definition as implemented (EHJ-CI 2022;23:e526; Radiology CTI 2021;3:e200563): adipose = voxels
in `[−190, −30]` HU; FAI = their mean; radial reach = one vessel diameter from the outer wall;
RCA traced over the proximal 40 mm with the first 10 mm excluded, i.e. 10–50 mm from the ostium.
Measured on this phantom (`pcat_rca1_proximal.jl`, 8 azimuthal sectors; in-plane lumen diameter
median 4.27 mm, centreline tilt 23.7° off z):

**1 — The construct itself carries +9.62 HU of bias.** Measured −66.70 vs truth −76.31 HU over
the covered arc: the one-diameter ROI is dominated by near-wall voxels, and the `[−190, −30]`
gate does not remove wall partial volume (it is a `c`-channel error at ROI level, not a
composition change). The 10 mm proximal exclusion buys nothing here — the excluded bit reads
+6.52 HU, *less* than the retained segment — but it is one slice (1076 voxels), so suggestive
only.

**2 — Azimuthal FAI variation is 95 % ROI-thickness artifact.** Across 8 sectors the FAI spread
is 16.89 HU peak-to-peak while the sectors' truth spread is 0.90 HU. Sector bias against the
sector's mean radial ROI depth: **r = −0.972** (r² = 0.95) — thin fat → more wall partial volume
→ FAI reads high (sector L: depth 1.89 mm, bias +21.5 HU; sector R: 2.52 mm, +5.5 HU). Any
per-sector FAI claim must control for pad thickness first, or wall PVE masquerades as regional
inflammation. (The difference estimator removes exactly this term — the wall cancels.)

**3 — z coverage is 60 %, and it is a reconstruction-window problem, not an analysis problem.**
The recon reaches 11.5–35.3 mm of the 10–50 mm segment: `RECON_Z_CM = 4.0` gives 40 mm of z and
only 23 slices survive the myocardium-plateau validity test. The fix is a taller reconstruction
window and a re-simulation; the script warns and titles figures with the actual arc range.

**4 — Restricting to the defined segment helps lipid, kills protein.** CCC w/l/p
0.716 / 0.790 / 0.028, RMSE 2.61 / 2.29 / 1.17 pp, bias −0.53 / −0.55 / +1.08 pp; HU bias
−1.21 HU geometric-PV (vs −4.39 all-vessel) but +5.18 HU clinical-gated. Protein's truth range
shrinks to 0.93 pp — smaller than its own bias — the range-limited metric again, in miniature.

Throughout, the MMD and clinical-FAI arms are **separate lines, never mixed**: MMD uses geometric
partial-volume avoidance (erosion) with no adipose gate — gating on measured HU and then scoring
that measurement is circular — while the clinical FAI keeps the `[−190, −30]` gate, which *is*
part of its definition.
