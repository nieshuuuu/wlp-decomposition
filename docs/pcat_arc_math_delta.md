# PCAT-arc mathematics not in `wlp_decomposition_math.pdf` — the delta, step by step

The PDF (§1–§9, equations (1)–(33)) is the SSoT for the **QRM-thorax arc**: the effective-material
forward model, the barycentric triangle, the poly2 calibration surface, the `σ_E(HU)`/`ρ` noise
model, the noise-ellipse MLE, the `σ_f`-weighted Huber-TV, the integrated-HU estimator, and the
5-HU detectability budget. This document derives what the **XCAT PCAT arc** added on top of it and
nothing else. Section numbers continue at §10 and equation numbers at (34) so the two documents
read as one.

**Where each PCAT-arc item's math lives:**

| item | in the PDF? | math home |
|---|---|---|
| 1. FEBio phantom + Oxford-gradient composition design | no | `pcat_deconv_design_math.md` (SSoT) — headline in §15 |
| 2. CT simulation chain | ≈ §2.4 (same chain) | only geometry constants differ; table in §15 |
| 3. QRM→XCAT collapse diagnosis (boundary PVE + chain bias) | no | **§11 here** |
| 4. RCA1 proximal FAI construct | no | **§13 here** |
| 5. Penalty-class study | no | `continuous_penalty_design.md` (SSoT) — headline in §15 |
| 6. Uniform-fat difference estimator | no | **§10 here** (no other home) |
| 7. FAI precision without ground truth | no — the PDF's `n_eff = N/2.1` is *inter-energy* correlation, a different mechanism | **§12 here** |
| 8. Real-scanner calibration (perpendicular offset, levers, clamp statistics) | §8 says "recipe transfers, numbers don't"; the math of *how* is new | **§14 here** |

---

## TL;DR — the delta in nine equations

| law | 中文 | where |
|---|---|---|
| `Δm_i = Σ_r (t_r − t_u) W[i,r]` | 差分抵消恒等式：非脂肪解剖 + 链结构精确消去 | (36) |
| error `∝ ‖δW‖ × 15 HU`, not `× 650 HU` | kernel 误差降为二阶（≈43× 压缩） | (37) |
| `f̂_r = poly2(T_u + Δt̂_r) − F_OFF` | 链单位锚定 + 单点校准转移 | (40)–(41) |
| `Δf = g_cm·c + g_δ·δ`, `g_δ ≈ (−3.2, +2.4, +0.8) pp/HU` | 解码只认差模误差（水/脂）；蛋白认共模 | (43) |
| `h_meas = a_E·h_th + b_E` per energy ⇒ `δ_chain = +3.58 HU` | 链偏置 = 仿射对比压缩，三条独立路线一致 | (44) |
| `CCC = 1/(1 + MSE/2σ_true²)` | 量程压缩 8× ⇒ metric/physics 分账 | (46) |
| `Var(mean_Ω) = σ²F/N`, `F = (1/N)Σ_k ρ(k)A(k)` | 空间相关的 ROI 均值方差；A = mask 自相关（一次 FFT） | (47) |
| `E[X∣X≤b] = μ − σ·φ(β)/Φ(β)` | `[−190,−30]` gate 的单侧截断偏置 | (48) |
| `‖dHU₇₀/dHU₁₅₀‖ = 1.375` on the water–lipid line | 真机 cohort 校准只除垂直分量 | (49) |

---

## §10. The uniform-fat difference estimator (`pcat/pcat_profile_diff.jl`)

Three generations of forward-modelled partial-volume correction (binary GTM → fractional + DoG →
measured nonparametric kernel) plateaued at 4.8–11 HU rms. The diagnosis: at the vessel wall
(+130 HU contrast) and the lung (−650 HU), a few percent of unmodelled response — FBP
shift-variance, angular streaks, chain nonlinearity — is tens of HU. The fix is to **cancel those
contrasts instead of modelling them**.

### Known

| symbol | meaning | value |
|---|---|---|
| `H_70, H_150` | actual acquisition's two VMIs | XCAT PCAT phantom, 512² @ 0.352 mm, 40 × 1 mm |
| `R_70, R_150` | reference acquisition's two VMIs | identical phantom, chain, and noise seed; **every fat cell set to one uniform composition** `u` |
| `u = (f_w, f_l, f_p)_u` | reference composition | a design input, known exactly (`uniform_fat_composition.csv`) |
| fat cells `r = 1…41` | 20 healthy shells + 20 diseased shells + label 29 | the unknowns' partition |
| `n_r(v) ∈ {0,…,27}` | 3× supersampled occupancy count of cell `r` at recon voxel `v` | from the label grid |
| poly2 | the PDF's calibration surface (9)–(10) | input convention: **chain HU**, not theory HU |
| fat↔fat contrast | `max_r ‖t_r − t_u‖` | ≈ 15 HU |
| cancellation floor | `‖H − R‖` ≥ 6 mm from any fat | **0.017 HU rms** over 2 M voxels (measured) |

### Want to know

Per-cell HU at both energies and the decoded `(f_w, f_l, f_p)_r`, judged against the phantom truth
by CCC / RMSE / bias.

### Assumptions

- **B1.** The chain is linear in a composition perturbation of ±15 HU. *(Verified by the
  cancellation floor; the chain is globally nonlinear — §11.4 — but the ±15 HU fat perturbation
  sits far inside its linear range.)*
- **B2.** The radial composition profile is smooth in distance. *(A solve-layer assumption only —
  it picks the basis in (39); the identity (36) does not use it.)*
- **B3.** The two acquisitions are voxel-for-voxel identical outside the fat composition
  (geometry, spectrum, projector, recon, seed). *(Asserted at run time: `D.slab == DR.slab`.)*
- **B4.** Shared noise seed. *(Simulation-only convenience: photon noise cancels too. A physical
  calibration phantom still cancels the deterministic chain structure — the term that dominated
  the forward-modelled attempts — and a real repeat scan pays `√2` on the standard error of the
  mean instead; see step 9.)*

### Steps

**Step 1 — linear measurement model.** By B1 any ROI mean is a linear functional of the cell
compositions plus everything else:

$$m_i \;=\; \sum_{r\in\text{fat}} t_r\, W[i,r] \;+\; C_i \tag{34}$$

*WHY:* recon linearity. *HOW:* `W[i,r]` = spill weight of cell `r` into ROI `i`; `C_i` = all
non-fat anatomy, its spill, and the chain's deterministic structure.

**Step 2 — the twin.** The reference obeys the same equation with `t_r ≡ t_u` and the **same**
`C_i` (B3):

$$m_i^{\mathrm{ref}} \;=\; t_u \sum_{r\in\text{fat}} W[i,r] \;+\; C_i \tag{35}$$

**Step 3 — the cancellation identity.** Subtract:

$$\Delta m_i \;\equiv\; m_i - m_i^{\mathrm{ref}} \;=\; \sum_{r\in\text{fat}} \big(t_r - t_u\big)\, W[i,r] \tag{36}$$

*WHY:* `C_i` is identical term by term, so non-fat anatomy, its spill, and the chain structure
cancel **exactly** — the measured floor is 0.017 HU rms. The only surviving unknown is fat↔fat
mixing at ±15 HU contrast.

**Step 4 — why the kernel became a nuisance (the error-order argument).** Let `δW` be the kernel
model error in `W`. The induced error in (36) is

$$\delta(\Delta m_i) \;=\; \sum_r (t_r - t_u)\,\delta W[i,r] \;\le\; \underbrace{\max_r\lVert t_r - t_u\rVert}_{\approx\,15\ \mathrm{HU}} \cdot \lVert \delta W\rVert \tag{37}$$

*WHY:* the same `δW` in a forward-modelled correction multiplies the full 650 HU boundary
contrast — a ≈43× suppression. *HOW verified:* the script sweeps
`(σ_xy, σ_z) ∈ {(0.5,0.4), (0.7,0.4), (0.9,0.5)}` and prints the result at each; CCC moves in the
third digit. If CCC ever starts tracking σ, the fat contrast has grown too large for B1 —
that printed sweep is the standing diagnostic.

**Step 5 — building `W` from geometry alone.** Blur the ROI indicator with a 3-D Gaussian
`G_σ` and integrate it against each cell's fractional occupancy:

$$W[i,r] \;=\; \frac{1}{27\,\lvert\mathrm{ROI}_i\rvert} \sum_{v} \big(G_\sigma * \mathbf{1}_{\mathrm{ROI}_i}\big)(v)\; n_r(v) \tag{38}$$

*WHY:* the fat ground truth never enters — `W` is geometry plus a nuisance kernel (step 4).
*HOW:* `n_r ∈ {0…27}` is the 3³-subvoxel occupancy count; the `1/27` normalises it to a fraction.
Each cell contributes ROIs at two erosion depths (`e` and `e+2`) purely to add rows.

**Step 6 — solve on a smooth basis.** Direct per-cell least squares hits the 1-mm-shell
collinearity (adjacent columns of `W` are nearly parallel — Rousset 1998). By B2, expand each
group's profile on a 10-knot hat basis `B` (knots at 1, 2, 3, 4, 6, 8, 10, 13, 16, 20 mm):

$$\hat a \;=\; \arg\min_a \big\lVert \Delta m - X_s\, a \big\rVert_2^2, \qquad X_s[i,\,(g,j)] \;=\; \sum_{k=1}^{20} W\big[i,\, r_{g,k}\big]\, B[k,j] \tag{39}$$

solved by QR, **no regularisation parameter** — the smoothness is carried by the basis, not by a
penalty. Per energy, per group; `t_r − t_u = (B\hat a)_r`. When the reference also uniformised the
>20 mm pericardial fat (label 29), that cell's difference is nonzero and enters as one free
column — otherwise its spill would pollute the outer shells' cancellation.

**Step 7 — level anchor, in chain units.** The recovered numbers are *differences*; the level
comes from the reference's own chain-measured deep-fat interior:

$$\widehat{\mathrm{HU}}_r^{(E)} \;=\; T_u^{(E)} + \widehat{\Delta t}_r^{(E)}, \qquad T_u^{(E)} \;=\; \big\langle R_E \big\rangle_{\text{deep fat interior}} \tag{40}$$

*WHY:* poly2's input convention is **chain HU** (PDF §5.1 fits measured HU to fractions, absorbing
the chain). Anchoring to the theoretical level instead injects the per-energy chain fat-level bias
(measured `−87.08/−59.21` vs theory `−82.67/−58.39`), which the decode amplifies along its steep
direction — measured cost **+11 pp water**. The 4.4 HU gap `T_u − T_u^{th}` is the chain's own
bias, not an estimator error; the recovered profile lives in chain units and is judged with that
measured offset removed.

**Step 8 — single-point calibration transfer.** The reference composition `u` is a known design
input — operationally a calibration insert — so poly2's decode offset *at that operating point* is
measurable and is subtracted from every cell:

$$\hat f_r \;=\; \mathrm{poly2}\big(\widehat{\mathrm{HU}}_r^{70},\, \widehat{\mathrm{HU}}_r^{150}\big) \;-\; \underbrace{\Big[\mathrm{poly2}\big(T_u^{70},\, T_u^{150}\big) - f_u\Big]}_{F_{\mathrm{OFF}}\ =\ (+1.16,\ +0.05,\ -1.21)\ \mathrm{pp}} \tag{41}$$

*WHY:* without it the anchor's own decode bias rides on every shell as a pure offset — protein
CCC 0.29 (zero scatter, `−1.19` pp offset); with it, 0.99.

**Step 9 — result and the noise account.** CCC water/lipid/protein **0.992–0.999 at erode
0/2/4**, RMSE ≤ 0.35 pp, bias ≤ 0.12 pp, profile-shape error 0.2–0.5 HU rms — and erosion stops
mattering, because boundary spill is cancelled rather than avoided. Honesty: with B4 the photon
noise cancels; on a real system the difference of two independent scans carries

$$\mathrm{Var}\big(\Delta m_i\big) \;=\; 2\,\sigma^2 F / N \tag{42}$$

i.e. `√2` on the standard error of the mean (with `F` from §12), while the deterministic chain
structure — the dominant term — still cancels for a physical calibration phantom. The 2020–2026
PCAT/FAI literature does not invert the PSF (empirical rescaling, Etter 2022; ESF documentation,
Lisi 2025), so this recovery is a genuine gap.

---

## §11. Why QRM-quality collapses on the PCAT phantom — and what the chain bias is

The PDF's held-out accuracy (§6) does not transfer to the PCAT geometry at small erosion:
erode-0 bias is `+11.6/−11.6` pp water/lipid. The diagnosis has four quantitative parts.

**Step 10 — the decode listens to the differential error only (water/lipid).** Write the VMI
errors as common mode and differential, `c = (Δh_{70}+Δh_{150})/2`, `δ = Δh_{150} − Δh_{70}`.
First-order propagation through the poly2 gradients at the PVAT operating point,
`∂f/∂h_{70} = (+0.0314, −0.0249, −0.0065)` and `∂f/∂h_{150} = (−0.0330, +0.0234, +0.0096)` per HU:

$$\Delta f \;=\; \underbrace{\big(\partial_{70}f + \partial_{150}f\big)}_{(-0.0016,\ -0.0015,\ +0.0031)}\, c \;+\; \underbrace{\tfrac{1}{2}\big(\partial_{150}f - \partial_{70}f\big)}_{(-0.032,\ +0.024,\ +0.008)}\, \delta \tag{43}$$

*WHY:* water and lipid pay ≈3.2 and 2.4 pp per HU of `δ` and essentially nothing for `c`;
anything perturbing the two VMIs *unequally* by a few HU is several pp of error. ⚠️ The blanket
statement fails for **protein**: its common-mode gain `+0.0031`/HU is 1.9× water's, and protein's
error is driven by `c` (a `−6.5` HU level offset → `−2.01` pp protein).

**Step 11 — the chain bias is an affine contrast compression, agreed by three routes.** Per
energy the chain maps theory to measurement affinely (r = 0.9997/0.9990):

$$h_{70}^{\mathrm{meas}} = 0.9754\, h_{70}^{\mathrm{th}} - 2.68, \qquad h_{150}^{\mathrm{meas}} = 0.9592\, h_{150}^{\mathrm{th}} + 0.60 \tag{44}$$

At the PVAT operating point `(−76.9, −53.7)` HU this predicts `δ_chain = +3.58` HU; the measured
deep-interior (erode 12) value is `+3.75` HU; and poly2's own baked-in differential
pre-correction is `−3.65` HU — three independent routes agreeing to ≈0.1–0.2 HU. The offset is
**lipid-selective** (bulk adipose +2.70, PVAT shells +3.42, myocardium +0.08, blood −0.13 HU):
the water/iodine two-basis VMI cannot represent a lipid-rich, protein-poor material, and the error
is largest at low keV. Corollaries: (i) feeding poly2 *theoretical* HU is the mistake, not the
surface — the exact linear inversion `f = G^{-1}h` is exact at truth HU but **worse** on images
(+8.4 pp lipid) because it carries no chain correction; (ii) blood/myocardium HU anchors are dead —
they carry no differential to anchor with.

**Step 12 — boundary PVE and the chain bias cancel structurally.** At erode 2, `δ = +1.61` HU vs
`+3.75` deep inside: PVE pushes `δ` down, the chain pushes it up, and both descend from the same
acquisition chain, so ≈60 % cancels by construction. **Fixing either term alone makes the result
worse** — never read an erosion sweep without knowing which decoder carries the chain.

**Step 13 — boundary PVE is nonlinear and projection-domain.** The measured projection is

$$p \;=\; -\ln \int S(E)\, e^{-\int \mu\, dl}\, dE \tag{45}$$

so a ray crossing a fat/lung or fat/muscle boundary mixes **exponentials**, not `μ`'s — the
spectral error is not any linear mixture of the two materials' HU, and no phantom material has the
`h_{150}/h_{70} ≈ 1.24` ratio the erosion-dependent HU change requires. A linear Gaussian blur of
the truth reproduces the common mode (r = 0.94–0.97) but gets `δ`'s **sign** wrong — image-domain
deconvolution is the wrong fix. Magnitudes: 1 % lung admixture = +0.6 pp lipid; 1 % cortical bone
= **−21 pp lipid**. The measured edge-spread FWHM is 1.00–1.12 mm (identical at both keV, since
both VMIs are affine in the same two basis images), but the boundary-*artifact* zone is 2–3 mm ≈
2–3× the FWHM — that, not the PSF, is what erosion must clear (hence erode 8 px = 2.81 mm;
shells 1–2 are structurally unmeasurable and are dropped, not eroded).

**Step 14 — the metric's share: CCC is range-relative.** With the identity

$$\mathrm{CCC} \;=\; \frac{1}{1 + \mathrm{MSE}/(2\sigma_{\mathrm{true}}^2)} \tag{46}$$

the PCAT truth spread `σ_true = (0.0306, 0.0356, 0.0051)` is **8.0/6.8/17.6×** compressed against
QRM's held-out spread — QRM's own held-out RMSE re-scored on the PCAT range gives CCC
0.712/0.820/0.526. Splitting the CCC gap at the bias-removed intermediate: **metric
38.6/35.2/96.9 %, physics 61.4/64.8/3.1 %** (w/l/p). Range-free, water and lipid are genuinely
≈2.4–2.7× worse than QRM; protein's apparent 0.59 pp is a *rectification* (50.9 % of voxels clamp
at the simplex wall, injecting +3.78 pp; unclamped RMSE is 4.27 pp) — on the honest quantity
protein is ~100 % physics. Also on record: `cond(G) = 16.86` is a **coordinate statement** — both
cached VMIs are affine in the same two basis images (round-trip 2.3×10⁻¹³ HU), so every keV pair
spans the same 2-D space and changing the pair buys exactly zero.

---

## §12. Precision of the FAI radial profile without ground truth

Accuracy needs truth and stays unavailable in a patient; **precision = reproducibility, and it
needs only a noise model**, which the patient's own scan carries in the fine-scale fluctuation of
homogeneous tissue. ⚠️ Distinct from the PDF's `n_eff = N/2.1` (inter-energy correlation
`ρ = 0.79` between the two VMI channels): this section is **spatial** correlation within one
channel. The two corrections multiply.

**Step 15 — exact variance of a mask mean over a correlated field.** For a region `Ω` with `N`
voxels, noise autocorrelation `ρ(k)`, and mask autocorrelation
`A(k) = Σ_x 1_Ω(x) 1_Ω(x+k)`:

$$\mathrm{Var}\Big(\tfrac{1}{N}\textstyle\sum_{x\in\Omega} n(x)\Big) \;=\; \frac{\sigma^2}{N}\, F, \qquad F \;=\; \frac{1}{N} \sum_k \rho(k)\, A(k), \qquad n_{\mathrm{eff}} = N/F \tag{47}$$

*WHY:* `Var = (1/N²)Σ_{x,y∈Ω}Cov` and the double sum collapses onto lags weighted by how many
voxel pairs realise each lag — which **is** the mask autocorrelation, one FFT of a mask that
already exists. *Check* (1-D interval): `A(k) = N − |k|` gives
`F = 1 + 2Σ_k (1−k/N)ρ_k` — the familiar taper formula is the special case. **F is
geometry-dependent; never hardcode it** (measured: 8.26 for a 1 mm ring in-plane, 30.6 for that
ring in 3-D, 46.6 for the full 3 mm CRISP-CT shell). Never clip negative `ρ` lobes; allow F < 1.

**Step 16 — validation, non-circularly.** Predicted standard error of the mean 2.403 HU vs
**2.504 HU measured** by sliding the same ring over 1728 placements in the detrended residual
field (4 % agreement); the naive per-voxel-standard-deviation`/√N` was 3.0× too small there, and
5.5–6.8× too short on the actual FAI geometries (honest 0.945 HU vs naive 0.101 for the 1 mm
ring). Estimator discipline: detrend each patch with a quadratic **first** (anatomy dominates:
ring-mean scatter 4.331 HU undetrended vs 2.504 detrended), FFT autocovariance, patch `P = 64`
(P = 32 manufactures a spurious −0.17 negative lobe).

**Step 17 — the `[−190, −30]` gate is a one-sided truncation, and it couples the estimate to the
noise.** For voxel values `X ~ N(μ, σ²)` gated at the upper limit `b = −30` HU (the −190 side
rarely binds for fat), the reported mean is the truncated-normal mean

$$\mathbb{E}\big[X \mid X \le b\big] \;=\; \mu \;-\; \sigma\, \frac{\varphi(\beta)}{\Phi(\beta)}, \qquad \beta = \frac{b - \mu}{\sigma} \tag{48}$$

*Measured at the risk threshold* `μ = −70` HU: bias `−5.41` HU and standard-deviation shrinkage
×0.852. Because (48) depends on `σ`, **the point estimate is itself noise-dependent**: raising
scan noise 10.5 → 15 HU drags the gated mean by `−0.74` HU — comparable to the whole error bar, so
a noisier scan reports a lower FAI *and* a wider bar.

**Step 18 — what the bar does not cover.** HU calibration bias moves every voxel together —
exactly zero contribution to the standard error of the mean, 100 % to the error. Contour
placement: 0.2 mm boundary error × 5–10 HU/mm radial gradient = 1–2 HU, ≈3× the bar, correlated
along the whole profile — the dominant term (and the term §10's difference structure suppresses,
since in the difference field the wall contributes ≈ 0). Label every bar *"precision within this
scan; does not bound scan-to-scan reproducibility."*

---

## §13. The FAI construct on the segment it is defined on (proximal RCA)

Definition as implemented (EHJ-CI 2022;23:e526): gate `[−190, −30]` HU, radial reach = one vessel
diameter, RCA traced 10–50 mm from the ostium. Three measured facts with the math that reads them:

**Step 19 — the construct's own bias.** The one-diameter ROI is dominated by near-wall voxels,
so FAI inherits the wall's partial volume: measured `−66.70` vs truth `−76.31` HU = **+9.62 HU**
construct bias; the gate does not remove it (it is not a composition change, so (48) does not
model it — it is the `c`-channel of (43) at ROI level).

**Step 20 — azimuthal FAI variation is ROI-thickness artifact.** Across 8 azimuthal sectors the
FAI spread is 16.89 HU peak-to-peak while the sectors' truth spread is 0.90 HU; regressing sector
bias on the sector's mean radial ROI depth gives `r = −0.972` (`r² = 0.95`): thin fat → more wall
partial volume → FAI reads high. **Any per-sector FAI claim must control for pad thickness
first** — and §10's difference field is the estimator that removes exactly this term.

---

## §14. Real-scanner calibration mathematics (what replaces a phantom)

The PDF's §8 states *which* numbers stop transferring; this section is the math of what can be
re-measured on the patient side, from the NAEOTOM work (P8/P13 rings, 3-patient subcutaneous
study).

**Step 21 — the water–lipid direction, and the perpendicular/parallel split.** A pure
water↔lipid composition change moves the measurement along the fixed direction

$$\frac{d\,\mathrm{HU}_{70}}{d\,\mathrm{HU}_{150}} \;=\; \frac{p_l(70)}{p_l(150)} \;=\; \frac{-111.7}{-81.2} \;=\; 1.375 \tag{49}$$

so any cohort-mean deviation from the ICRU-44 adipose point decomposes into a **parallel**
component (indistinguishable from composition — leave it; it is common-mode and cancels in group
differences) and a **perpendicular** component (**provably instrument** — remove it). Measured on
3 patients: 6.5 HU total = 5.58 ∥ + 3.27 ⊥, with two of three between-patient differences lying
60–66° off the water–lipid line. This replaces per-patient subcutaneous anchoring, which fails
three independent ways (within-patient spread 3.55–11.8 HU > between-patient 3.0 HU; subcutaneous
fat sits where the 180 mm-FOV recon is not quantitative, room-air error +174 to +207 HU; SAT
attenuation is disease-correlated, so the anchor moves with the grouping variable).

**Step 22 — the leverage that disqualifies 3-material at 70/150 as quantitative.** Through the
sliver geometry (PDF §3), 1 HU at 70 keV moves `f_l` by

$$\frac{\partial f_l}{\partial h_{70}}\bigg|_{3\text{-mat}} = 2.78\ \mathrm{pp/HU} \qquad \text{vs} \qquad \frac{\partial f_l}{\partial h_{70}}\bigg|_{2\text{-mat}} = 0.90\ \mathrm{pp/HU} \tag{50}$$

(3.11×) — consistent with the observed 3-material `f_l = 0.64–0.86` on subcutaneous fat where MRI
PDFF says 0.90–0.94 and the 2-material decode says 0.949.

**Step 23 — endpoint-error invariance along a column of `G`.** With `m = f_l q_l + f_p q_p`, a
pure rescaling of the protein endpoint `q_p → (1−ε)q_p` is an error **along the protein column**,
so the lipid solve is untouched:

$$\Delta f_l \;=\; 0 \ \text{(exactly; numerically} < 10^{-5}\ \text{for}\ \varepsilon\ \text{to 20 %)}, \qquad f_p \to \frac{f_p}{1-\varepsilon} \tag{51}$$

*WHY it matters:* the protein anchor being theoretical is survivable — only `f_p` rescales — even
though the lab holds two incompatible protein anchors (collagen +135/+167 vs NIST +271/+290 HU, a
factor ≈2).

**Step 24 — clamp statistics: never pool clamped values.** For a fraction whose truth is ≈0
(iodine in fat), per-voxel decodes are `X ~ N(b, σ²)` and the physical clamp `max(X, 0)` is a
one-sided rectifier: pooling clamped values measures the rectified mean, not `b` — measured
clamped means +0.64/+0.91 vs unclamped **−0.41/−0.58** mgI/mL (wrong sign). Estimate `σ` from the
**median of the positives** (half-normal: `median = 0.6745 σ`), which the clamp cannot touch;
estimating from their mean overstates the tail. The pooled unclamped value being negative at
10–20× its standard error means it measures the uncorrected spectral bias `b`, not iodine — and
`b` drifts 0.6–0.8 mgI/mL from isocentre to periphery, which is the measurement that kills every
off-position zero-anchor (a valid anchor must be position-matched: the ring's own far band, or
epicardial fat at equal radius).

---

## §15. Pointers — math that lives elsewhere (do not re-derive here)

**Phantom composition design** (item 1) — SSoT `pcat_deconv_design_math.md`. Headline: the
tissue profile is the heat kernel

$$T(r) \;=\; A + B\, e^{-r^2/(2s^2)} \tag{52}$$

fitted to the clinical HU curve **first** (`(A,B)` closed-form, only `s` gridded), then the
Woodard-1986 adipose prior applied **once**, importance-weighted at the fitted tissue HU — no
closure parameter, no frozen-ratio transplant. The step is smoothing, not deconvolution: the
forward blur moves the model by ≤ 0.03 HU at the fitted parameters.

**Penalty-class design** (item 5) — SSoT `continuous_penalty_design.md`. Headline: the
half-quadratic neighbour weight is `c = λ φ′(g)/g`; the true inter-shell step (≈0.005 in `f_l`)
sits 8× below the Huber knee `ε = 0.04`, so the shipped TV already operates in its quadratic
regime inside the fat — the penalty family cannot move the shell-mean deliverable. The null-space
principle (put the truth's local model — affine ramps — in the penalty's null space) selects
second-difference `:l2_2nd`, λ-insensitive at plateau; the radial-coordinate loss with
interior-estimated `g(d)` is the per-voxel oracle (0.027 vs the ≈0.08 structural ceiling of all
spatial penalties).

**CT simulation chain** (item 2) — identical chain math to PDF §2.4 (dual-kVp EICT → Cong
water/iodine basis → FBP/FDK → two VMIs); only the constants differ: XCAT PCAT phantom instead of
the QRM stadium, 3-D FDK cone-beam (edge slices lost to the myocardium-plateau test), 512² @ 18 cm
FOV = 0.352 mm/px, 40 × 1 mm slices, no iodine anywhere, VMIs at 70/150 keV feeding the same
`wlp_model_70_150.toml`.
