# The difference estimator — `pcat/pcat_profile_diff.jl`

Reference subtraction + within-fat unmixing + single-point calibration transfer. Single source of
truth for the algorithm; the script is the implementation (branch
`feat/penalty-l2-gaussian-profile`; label-29 extension in commit `debf543`).

---

## The core identity

The chain is linear in the reconstruction, so the mean of any probe region is

$$m_i \;=\; \sum_{r\in\mathrm{fat}} t_r\, W[i,r] \;+\; C_i$$

- `m_i` — VMI mean over probe region `ROI_i`, in HU; one per energy (70 / 150 keV), superscript
  omitted.
- `t_r` — **the unknown**: the VMI level the chain assigns to bulk cell-`r` material, in chain
  units (not NIST theory). Fat cells `r = 1…41`: 20 healthy + 20 diseased 1-mm distance shells,
  plus the >20 mm pericardial fat (label 29).
- `W[i,r]` — the share of `ROI_i`'s mean signal sourced from cell `r`: raise cell `r` by 1 HU and
  `m_i` moves by exactly `W[i,r]` HU. Mathematically, the ROI mean of cell `r`'s PSF-blurred
  occupancy field (step 2). Dimensionless; `Σ_r W[i,r] ≤ 1`, with equality iff the ROI's blur
  footprint lies entirely in fat.
- `C_i` — everything that is not fat: anatomy, its spill into the ROI, and the chain's
  deterministic structure.

`C_i` is the term three generations of forward-modelled partial-volume correction (binary GTM →
fractional → measured kernel; Fourier-feature deconv) could not model: against +130 HU (wall) and
−650 HU (lung) contrasts, a few percent of unmodelled shift-variant response is tens of HU. All
three plateaued at 4.8–11 HU rms. The ladder is kept runnable as controls —
`pcat_profile_pvc.jl`, `pcat_profile_gtm{,2,3}.jl`, `pcat_profile_ffd.jl`.

**So do not model `C_i` — cancel it.** Acquire a second, identical scan — same phantom, same
chain, same noise seed — with every fat cell set to a single known composition `u`
(`uniform_fat_composition.csv` → `pcat_acq_uniform.jls`; `u` is a design input, not a
measurement). The reference obeys the same equation with `t_r ≡ t_u` (the chain level of `u`) and
the same `C_i`. Subtract:

$$\Delta m_i \;\equiv\; m_i - m_i^{\mathrm{ref}} \;=\; \sum_{r\in\mathrm{fat}} \big(t_r - t_u\big)\, W[i,r]$$

Non-fat anatomy and its spill cancel exactly — measured floor 0.017 HU rms over 2 M voxels ≥6 mm
from fat. The only surviving unknown is fat↔fat mixing at ±15 HU contrast, so a kernel error `δW`
now multiplies 15 HU instead of 650:

$$\delta(\Delta m_i) \;=\; \sum_r (t_r - t_u)\,\delta W[i,r] \;\lesssim\; 15\ \mathrm{HU}\times\lVert\delta W\rVert$$

This is why sweeping σ from (0.5, 0.4) to (0.9, 0.5) mm barely moves the result (the script
prints this sweep on every run): the kernel is demoted from physics-that-must-be-right to a
nuisance parameter.

---

## The four steps

**1 — Difference data.** `H` and `R` are the actual and reference VMI volumes (subscript = keV).
`ROI_i` = one (group, shell) cell intersected with the erode-`e` fat mask (`e ∈ {0, 2, 4}` recon
px; 1 px = 0.352 mm; kept if ≥ 30 voxels):

$$\Delta m_i^{70} = \big\langle H_{70} - R_{70}\big\rangle_{\mathrm{ROI}_i}, \qquad \Delta m_i^{150} = \big\langle H_{150} - R_{150}\big\rangle_{\mathrm{ROI}_i}$$

Each cell contributes ROIs at depths `e` and `e+2` — two equations per cell, extra leverage
on `W`.

**2 — `W` from geometry alone.** Let `χ_r(v) = n_r(v)/27` be cell `r`'s fractional occupancy at
recon voxel `v` (labels box-counted at 3× per axis, `n_r ∈ {0,…,27}`), and `G_σ` a 3-D Gaussian
with σ = (σ_xy, σ_z) in mm (converted to voxels inside `pcat_blur3`). Then

$$W[i,r] \;=\; \frac{1}{\lvert\mathrm{ROI}_i\rvert} \sum_{v} \big(G_\sigma * \mathbf{1}_{\mathrm{ROI}_i}\big)(v)\;\chi_r(v)$$

Because the Gaussian is symmetric this equals the ROI mean of `G_σ * χ_r` — the blurred-occupancy
definition above — but costs one blur per ROI instead of one per cell. Ground truth never enters
`W`: geometry plus a nuisance kernel.

Concretely, `W` is a table of numbers, not a formula. The blur turns cell `r`'s shape into a soft
footprint `(G_σ * χ_r)(v)` — equal to 1 deep inside the cell, decaying like a Gaussian tail
outside — so every voxel's value is a weighted average of the cell levels, and averaging over the
ROI averages the weights. Worked 1-D example (1 mm shells, a voxel at the middle of shell `k`):
at σ = 0.5 mm its value is 68 % own shell, 16 % each neighbor, 0.1 % next-but-one; at
σ = 0.9 mm, 42 % / 24 % / 4.5 %. The real `W` is this arithmetic averaged over the actual 3-D
ROI shape, so it comes out near-banded — each row puts ≈ 0.4–0.7 on its own shell and spreads
the rest over the neighbors — and with 1 mm shells the adjacent columns are nearly parallel, the
geometric origin of the collinearity that step 3's basis absorbs. `W` is exactly Rousset's
**geometric transfer matrix** (GTM) from PET partial-volume correction, built here on fractional
occupancy; `Δm = W Δt` reads "each measured ROI mean is a known weighted average of the unknown
cell levels — invert the averaging."

Two structural remarks. The radially symmetric decay lives in the *kernel* (isotropic in-plane,
separate σ_z), not in `W`: `W[i,r]` is that kernel sandwiched between two actual shapes, a
Gram-matrix element with no symmetry of its own — which is why arbitrary partitions need no
change here. And the σ sweep moves `W`'s diagonal from ≈ 0.68 to ≈ 0.42 while the answer barely
moves: that is the quantitative meaning of "the kernel is a nuisance" (a `W` error multiplies
±15 HU). The true PSF is not Gaussian (FBP negative lobes, shift variance); that shape error is
exactly the `δW` the same contrast suppresses.

**3 — Unmix on a smooth basis.** Solving all 40 shells directly hits 1-mm-shell collinearity
(adjacent columns of `W` nearly parallel — Rousset 1998). The profile is smooth, so expand each
group on a 10-knot hat basis `B` (knots at 1, 2, 3, 4, 6, 8, 10, 13, 16, 20 mm; row `k` = shell,
column `j` = basis function):

$$\Delta m = X_s\, a, \qquad t_k - t_u = \sum_j B[k,j]\, a_j, \qquad X_s\big[i,(g,j)\big] = \sum_k W\big[i, r_{g,k}\big]\, B[k,j]$$

QR least squares, no regularization parameter — the smoothness lives in the basis. Solved once
per energy; the result is `Δt_k = t_k − t_u` per shell, in chain HU. Commit `debf543` also
uniformizes the >20 mm pericardial fat (label 29) and gives it one free column; otherwise its
spill pollutes the outer shells' cancellation.

**4 — Anchor and decode (both load-bearing).**

$$\widehat{\mathrm{HU}}_k^{(E)} = T_u^{(E)} + \widehat{\Delta t}_k^{(E)}, \qquad \hat f_k = \mathrm{poly2}\big(\widehat{\mathrm{HU}}_k^{70},\, \widehat{\mathrm{HU}}_k^{150}\big) - F_{\mathrm{OFF}}$$

- *Level anchor.* `T_u` is the chain-measured level of the reference's own deep fat interior
  (`pcat_diff_anchor`) — the measured version of `t_u`. Do not anchor to theory: `poly2` (the
  quadratic calibration surface of `wlp_decomposition_math.pdf` §5.1, HU pair → volume fractions)
  expects chain HU by convention, and the chain's fat-level bias (≈ −4.4 HU) would be amplified
  along the decode's steep direction into **+11 pp water**.
- *Single-point calibration transfer.* `u` is a known design input — operationally a calibration
  insert — so poly2's decode offset at that operating point is measurable:
  `F_OFF = (+1.16, +0.05, −1.21)` pp W/L/P, subtracted from every cell. Without it that offset
  rides on every shell: protein CCC 0.29 (pure offset, zero scatter); with it, 0.99.

---

## Results and honest boundaries

CCC W/L/P **0.992–0.999** at erode 0/2/4, RMSE ≤ 0.35 pp, profile-shape error 0.2–0.5 HU rms.
Erosion stops mattering: boundary spill is cancelled, not avoided (the standard readout needs
2.81 mm of erosion to bring the bias from ±11.6 to ±0.9 pp).

Honesty, as stated in the script header. The shared seed cancels photon noise too —
simulator-only; a real repeat scan pays `√2` on the standard error of the mean. **Measured**
(2026-08-12, reference re-simulated with an independent seed via the new `PCAT_SEED` knob;
artifacts `pcat_profile_diff_seed7777.{csv,png}`): the per-voxel cancellation floor rises from
0.017 to **14.80 HU rms — exactly `√2 · σ_70` (14.79)** — pure variance, zero bias (mean
+0.03 HU). The deliverable at the primary kernel becomes **CCC 0.87 / 0.93 / 0.82 (w/l/p),
RMSE 1.7 / 1.4 / 0.33 pp, bias ≤ 0.5 pp, at erode 0** — the deterministic cancellation survives
independent noise (bias stays sub-pp); the price is variance only. Two design consequences:
(1) the erosion preference flips — erosion now only costs voxels (erode 4 collapses to CCC
0.17–0.38), so the noisy variant runs at erode 0; (2) the kernel is no longer a free nuisance
when ROIs are noisy (σ sweep spreads water CCC 0.81–0.90 at erode 0). On a physical phantom the
reference can be scanned `k` times, dropping the penalty from `√2` toward 1
(`σ_diff² = σ_actual² + σ_ref²/k`). **Measured at k = 3** (seeds 7777/8888/9999 averaged, `PCAT_UNIFORM_FAT29=1` — the reference
must uniformize ALL fat, see below; GLS row weights `√n_i` in the solve; kernel at the measured
ESF σ): CCC **0.92 / 0.96 / 0.89–0.90** (w/l/p) at erode 0 — water and lipid clear 0.9, protein
sits at the line (0.901 only at the ESF band's lower edge; its deterministic floor is
kernel-model error, the remaining principled lever a measured non-Gaussian kernel for `W`). Per voxel, the
no-knob empirical-Bayes shrinkage to per-label precision-weighted means (`PCAT_DIFF_SHRINK=1`)
reaches **98th-percentile |error| 4.5 / 3.7 / 0.7 %** — at label-scale effective resolution (on
real anatomy such a map smooths away focal deviations; say so in captions). Region-level numbers
must come from the solve or the shrinkage map, **never from a TV map**: per-label means off the
TV map are biased (protein CCC 0.18, bias +1.2 pp — TV mixes neighboring labels), while the
shrinkage map, which never mixes across labels, keeps them clean. The term that defeated the forward models is the chain's
*deterministic* structure, and a physical calibration phantom cancels that as well — standard
reference-phantom practice. The recovered profile lives
in chain units; its 4.4 HU global offset from theoretical NIST HU is the chain's own fat-level
bias, absorbed by poly2's convention, not an estimator error (the gap between the bold and faint
dashed truth curves in the figure).

In one sentence: replace "model the partial-volume effect" with "subtract one uniform-fat
reference acquisition that removes every large contrast together with the chain structure," solve
the remaining low-contrast fat↔fat mixing by one least-squares fit on a smooth radial basis, and
transfer calibration at the reference point. The 2020–2026 PCAT/FAI literature never inverts the
PSF (empirical rescaling — Etter 2022; ESF documentation — Lisi 2025); this recovery is a real
gap.

---

## What can change, and what cannot

The identity assumes neither the composition nor any symmetry — those assumptions live in the
solve (step 3) and the transfer (step 4). It needs exactly two things:

1. the two acquisitions are voxel-for-voxel identical outside the fat composition (geometry,
   chain, seed) — asserted at script line 33, `D.slab == DR.slab`;
2. the chain is linear over the perturbation (±15 HU now, far inside its linear range).

`t_r` never enters `W`; symmetry is never used.

**Changing the shell compositions — works as is.** That is the design target (the current 20
shells already carry a gradient, different per group). A new composition CSV needs only the
actual acquisition re-simulated (same seed); the reference is untouched — `u` is a design choice,
independent of the object. Three measurable limits:

1. *Linearity*: the residual scales as `δW × |t_r − t_u|`. The full physiological span
   (`f_l` 0.6 → 0.95 ≈ ±35 HU at 70 keV) is only 2–3× the current contrast; center `u` in the
   composition cloud. The σ sweep is the standing diagnostic — when CCC starts tracking σ, the
   contrast has outgrown the nuisance regime.
2. *`F_OFF` is a constant correction at `u`*: the residual decode bias grows with distance from
   `u`. A wide composition cloud calls for a multi-point reference (a multi-insert phantom). Not
   needed yet.
3. *The hat basis assumes radial smoothness*: arbitrary shell-to-shell jumps need the
   `basis=false` per-cell branch, which pays the collinearity back.

**Breaking ring symmetry — identity holds; two parts change.** `W` is built from fractional
occupancy, so cells can be any shape (sectors, blobs, asymmetric patches); only the partition
(`cell_of`/`FRAC`) and the basis (radial hat → sector × radial, or per-cell) change. The real
constraint is conditioning: cells smaller than the spill scale (PSF FWHM ≈ 1 mm;
boundary-artifact zone 2–3 mm) make columns of `W` collinear — merge cells or lean on the basis.
Azimuthal resolution is therefore bounded below by a few PSF widths, and smaller cells mean fewer
voxels: on a real system the standard error of the ROI mean grows as `1/√n` (hidden here by the
shared seed). Notably, this is the right tool for per-sector claims: the RCA1 analysis showed
95 % of azimuthal FAI variation is pad-thickness artifact (sector bias vs ROI depth,
r = −0.972) — wall partial volume — and the wall cancels exactly in the difference.

**The one fatal change: different geometry between the two acquisitions.** Then the anatomical
cancellation is gone and only the chain structure cancels. This is not hypothetical — it is real
CT: a patient has no uniform-fat twin; a physical calibration phantom cancels the scanner-side
chain bias only, and anatomical spill falls back to erosion/GTM. Change composition freely, break
symmetry freely — as long as both acquisitions change together. Once they differ, the method
degrades to chain calibration.

---

## Does it need the labels?

Labels serve as geometry only, never as composition truth ("the fat ground truth never enters").
Three roles; only one is irreplaceable, and it is the twin-acquisition requirement, not a label
requirement:

| role | label-free substitute | cost |
|---|---|---|
| partition defining the unknowns (`cell_of`/`FRAC`) | fat segmentation + Euclidean distance transform | ≈ none — the partition is a discretization choice |
| sub-voxel occupancy in `W` (3× supersampling) | voxel-level segmentation mask | contour error enters `W`, suppressed to second order by the difference |
| constructing the uniform-fat reference | none — you must know where fat is to set it to `u` | inherent to the twin, independent of the analysis side |

*Partition.* The unknown is really the smooth function `t(d)` (`d` = distance to the outer vessel
wall; shell `k` covers `(k−1, k]` mm); the hat basis already treats it that way, and the shells
are just its quadrature grid. A real image supplies the same ingredients: a fat mask (threshold,
active contour, or traced rings) plus the distance transform. ROIs are arbitrary probes — traced
rings are legitimate rows of `W`.

*`W` accuracy.* The difference makes contour error cheap. In clinical FAI, contour placement is
the dominant error (0.2 mm × 5–10 HU/mm wall gradient = 1–2 HU, ≈ 3× the error bar) because the
wall edge carries +130 HU of contrast. In the difference field the wall contributes ≈ 0: a
mis-included wall voxel only dilutes the cell toward `t_u`; a fat voxel assigned to the
neighboring cell smooths the profile — the same account as before, `δW` × 15 HU instead of × 650.
And the solve needs consistency, not truth: the ROI means and `W` use the *same* mask, so a wrong
mask stays internally consistent and errs only through the geometry-vs-physics mismatch, again
suppressed by the ±15 HU contrast.

*The irreplaceable one.* Building the reference requires knowing which voxels are fat.
Simulation has the material map; a manufactured phantom is its own drawing; a patient has
neither — which closes the loop: on a patient, the method degrades to chain calibration.

**Measured, label-free rehearsal** (`pcat_profile_diff_labelfree.jl`, 2026-08-12): the estimator
run with zero label input — fat from the HU gate, vessels from image segmentation
(fat-embedded non-fat tubes), distance from an image EDT, cells = (component, 1 mm bin), anchor
from the reference's own image-segmented fat; labels used for scoring only. Two findings.
(1) **Label-free forces the all-fat reference**: the image cannot distinguish reference-covered
fat from uncovered fat, so any fat the reference did not uniformize poisons the anchor and
dilutes the cells — with the f29 reference the image-side anchor lands within 0.4 HU of the
label-side one. (2) With the anchor fixed, the label-free estimator is **unbiased**
(cell bias ≤ 0.2 pp) but region-level CCC collapses (0.07/0.23/0.56) because the automatic
segmentation fragments the vessels (13 components for 6 vessels), corrupting the distance
coordinate; per-voxel p98 degrades ≈ 2× (7.7 / 8.2 / 1.2 %; protein still ≤ 5 %). The geometry
price is therefore a *segmentation-engineering* cost, not an estimator cost — clinically, traced
centerlines (which the PCAT workstation already provides on patients) supply exactly the
geometry the automatic segmentation failed to.

**The decisive prior-free control** (naked 1 mm-binned means of the anchored difference — no
basis, no `W`, no shrinkage): with the TRUE vessel distance the profile replicates to
**0.96 / 0.93 HU rms** (healthy/diseased); with the auto-segmented distance it collapses to
8.5 / 26 HU. So the priors are polish (1 → 0.5 HU), not load-bearing; the one load-bearing
input is *where the vessels are* — clinically an input (tracing), not a prior. The prior-free
MMD route follows: per-bin `(H_70, H_150)` difference means → poly2 + single-point transfer →
composition profile, no shape assumption anywhere.
