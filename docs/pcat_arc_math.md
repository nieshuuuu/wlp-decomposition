# The mathematics of the PCAT arc, end to end

One forward model, three inverse problems against it. The whole arc is the composition

$$y(d) \;\xrightarrow{\ \S3\ \mathrm{design}^{-1}} \; t^\* \;\xrightarrow{\ \S2\ \mathrm{chain}} \; (h_{70}, h_{150}) \;\xrightarrow{\ \S4,\S5\ \mathrm{decode}} \; \hat f \;\xrightarrow{\ \S6\ \mathrm{score}} \; \mathrm{CCC}$$

where `y(d)` is the Oxford clinical FAI gradient, `t*` the phantom's designed truth, `h` the two
reconstructed VMIs, and `f̂` the recovered water/lipid/protein fractions. Section 3 inverts the
chain's blur to *design* the truth; §4 inverts its mixture map per voxel; §5 inverts its spatial
mixing exactly. Each section states the load-bearing law and defers the full derivation to its
own document (`pcat_deconv_design_math.md`, `pcat_pve_diagnosis_math.md`,
`pcat_profile_diff_math.md`, `wlp_decomposition_math.pdf`, `continuous_penalty_design.md`).

---

## §1. The objects

A tissue is a point on the 2-simplex: volume fractions `f = (f_w, f_l, f_p)` with
`f_w + f_l + f_p = 1`, `f ≥ 0`. Linear attenuation is volume-additive —
`μ_eff(E) = Σ_v f_v μ_v(E)`, exact, not an approximation (PDF §2.1) — and water defines HU zero,
so a mixture's VMI HU is **exactly barycentric**:

$$\mathrm{HU}_{\mathrm{mix}}(E) \;=\; f_l\, p_l(E) + f_p\, p_p(E), \qquad p_w \equiv 0$$

with endpoints at the canonical pair (70 / 150 keV): lipid `(−111.7, −81.2)`, protein
`(+270.6, +290.1)` HU. A measurement is a point `h = (h_70, h_150)` in the HU plane; the
noiseless locus of physical tissues is the (near-collinear) triangle spanned by the three
endpoints. This map — composition to HU plane — is the *material tier* of the forward model, and
it is the only tier that is exact.

## §2. The forward model, in three tiers

**Tier 1 — material (exact):** §1 above.

**Tier 2 — chain (affine + a boundary term):** the acquisition
(dual-kVp EICT → water/iodine basis → FBP → VMI synthesis) does not return tier-1 HU. Per
energy it is an affine contrast compression,

$$h_E^{\mathrm{meas}} \;=\; a_E\, h_E^{\mathrm{th}} + b_E, \qquad (a_{70}, b_{70}) = (0.9754,\, -2.68), \quad (a_{150}, b_{150}) = (0.9592,\, +0.60)$$

plus, within 2–3 mm of any material boundary, a **nonlinear projection-domain term**: the
measurement is `p = −ln ∫ S(E) e^{−∫μ dl} dE`, so rays mix exponentials, not `μ` values, and the
boundary error is not any linear mixture of the adjacent materials' HU (its differential
component even has the opposite sign from a linear blur). Full anatomy: `pcat_pve_diagnosis_math.md`.

**Tier 3 — spatial (linear in the recon):** the mean of any probe region is

$$m_i \;=\; \sum_{r\in\mathrm{fat}} t_r\, W[i,r] \;+\; C_i$$

with `t_r` the chain-level of cell `r`'s material, `W[i,r]` the (geometry × PSF) spill share of
cell `r` into region `i`, and `C_i` everything non-fat. Full anatomy: `pcat_profile_diff_math.md`.

## §3. Inverse #0 — designing the truth (Oxford curve → `t*`)

The phantom must be built so that *simulating it returns the clinic's curve* — i.e. the designed
tissue profile is the clinical profile seen **before** the chain's blur. Fit a heat-kernel
profile through the forward blur, entirely in HU space:

$$T(r) = A + B\, e^{-\max(r,0)^2/(2s^2)}, \qquad \hat{(A,B,s)} = \arg\min \sum_i \frac{\big[(W_\sigma T)(d_i) - y_i\big]^2}{s_i^2}$$

(`W_σ` = row-normalised Gaussian blur; `s_i` = the standard error of the cohort-mean HU at layer
`i`, and the inverse-variance weighting is load-bearing; `(A,B)` solve in closed form, only `s`
is gridded; the `max(r,0)` continues the profile inward as a constant — no wall term). Then
the composition prior is applied **once**, at the fitted tissue HU: each shell's truth is the
Woodard-1986 adipose cloud conditioned on its HU,

$$t^\*_i \;=\; \mathbb{E}_{\mathrm{Woodard}}\big[f \mid \mathrm{HU} = T(d_i)\big]$$

Because the fitted `s ≫ σ`, the blur moves the model by ≲ 0.2 HU (Gaussian family; measured
refit sensitivity ≤ 0.19 HU over the full σ sweep) — the step is smoothing, not deconvolution,
and one HU measurement leaves exactly one degree of freedom, which the prior closes. Full
derivation: `pcat_deconv_design_math.md`.

## §4. Inverse #1 — the per-voxel decode, and why the boundary defeats it

The decode is the QRM-calibrated quadratic surface (PDF §5.1),
`f̂ = c^T φ(h_70, h_150)` normalised to the simplex, plus the σ_f-weighted Huber-TV map step. It
inverts tier 1 *and* tier 2's affine part simultaneously — the surface was fitted on chain HU, so
the chain bias is baked into its coefficients (feeding it theoretical HU, or replacing it by the
exact-physics `G^{-1}`, is measurably worse). Its error budget is governed by one lever, the
common-mode / differential decomposition (`c = (Δh_70+Δh_150)/2`, `δ = Δh_150 − Δh_70`):

$$\Delta f \;=\; \underbrace{(\partial_{70}f + \partial_{150}f)}_{\approx\,0\ \text{(w,l)}}\, c \;+\; \underbrace{\tfrac{1}{2}(\partial_{150}f - \partial_{70}f)}_{(-3.2,\ +2.4,\ +0.8)\ \mathrm{pp/HU}}\, \delta$$

Tier 2's boundary term feeds `δ` directly, so the decode fails within 2–3 mm of every boundary —
a **geometric** problem: no penalty family repairs it (`continuous_penalty_design.md`), erosion
past the artifact zone does (erode 8 px = 2.81 mm; bias ±11.6 → ±0.9 pp in the shells ≥ 3,
n ≥ 200 regime; ≈ ±1.2 pp in the stricter n ≥ 500 canonical). What erosion cannot
recover (shells 1–2, thin diseased shells) stays unmeasurable on this route. Full anatomy and
the erosion sweep: `pcat_pve_diagnosis_math.md`.

## §5. Inverse #2 — the difference estimator (exact inversion of tier 3)

Acquire the twin: identical phantom, chain, and seed, every fat cell at one known composition
`u`. Subtracting the two acquisitions annihilates `C_i` term by term:

$$\Delta m_i \;=\; \sum_{r\in\mathrm{fat}} (t_r - t_u)\, W[i,r]$$

— tier 3 becomes an exactly-posed linear system in the fat unknowns alone, with every large
contrast (wall +130 HU, lung −650 HU) and the chain's deterministic structure cancelled; the
kernel error now multiplies ±15 HU of fat↔fat contrast instead of 650 and becomes a nuisance.
Solve on a smooth radial basis (no λ), then close the loop with tier 2 by two calibrations at
the reference point: anchor the level to the reference's own chain-measured `T_u`, and subtract
poly2's decode offset there (`F_OFF`) — the reference acts as a calibration insert. Full
derivation: `pcat_profile_diff_math.md`.

## §6. Scoring, and what each rung achieves

The MMD routes are scored against `t*` by Lin's concordance,

$$\mathrm{CCC} \;=\; \frac{1}{1 + \mathrm{MSE}/(2\sigma_{\mathrm{true}}^2)}$$

which is **range-relative**: the PCAT truth spread is 8.0× / 6.8× / 17.6× (w/l/p) narrower than
QRM's, so identical physics scores lower here — QRM's own held-out accuracy re-scored on this
range gives CCC 0.712 / 0.820 / 0.526, the fair ceiling for the per-voxel route. The ladder:

| route | inverse problems used | CCC w/l/p |
|---|---|---|
| decode, no erosion | §4 alone at the boundary | 0.09 / 0.11 / 0.57 |
| decode + erode 8 (canonical: shells ≥ 3, n ≥ 500; 23 regions, recomputed from `pcat/pcat_ct/pcat_20layer.csv`) | §4 past the artifact zone | 0.88 / 0.91 / 0.36 |
| difference estimator, erode 0/2/4 | §5 (+ §4 only at the reference point) | **0.992–0.999** all three |

Two readout lines are never mixed: the MMD line uses geometric erosion and no adipose gate;
the clinical FAI line keeps its defining `[−190, −30]` HU gate — whose own biases (construct
+9.62 HU, azimuthal thickness artifact r = −0.972) are quantified in
`pcat_pve_diagnosis_math.md`.

## §7. What transfers to a real scanner

Structural (transfers as mathematics): tier-1 exactness; the tier-3 identity and the difference
trick; the `Δf` lever; the CCC range argument. Chain-specific (must be re-measured per system):
`(a_E, b_E)`, the poly2 coefficients, `Σ`/noise, `T_u`, `F_OFF`. The one thing with no patient
substitute is the twin itself — a physical calibration phantom cancels the scanner-side chain
structure only, so on a patient the anatomical part of `C_i` falls back to erosion, and §5
degrades to chain calibration (`wlp_transfer_checklist.md`).
