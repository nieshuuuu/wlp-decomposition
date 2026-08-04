# Moving the WLP model to a new CT — what must be re-measured, and what cannot be

`wlp_decomposition_math.md` §8 says the recipe transfers and none of the numbers do. That is true
but not actionable. This page is the actionable version: every number in `wlp_model_70_150.toml`,
classified by **which slot it enters**, because that — not how hard it is to measure — decides
whether getting it wrong costs you bias or only variance.

> Endpoints enter the **data** side ⇒ an endpoint error is a first-order **bias**; it does not
> average away.
> Noise lines and ρ enter only through **Σ** (the weight side) ⇒ they cannot bias $\hat f$, only set
> $\sigma_f$ and the TV weight. Skippable at Σ = I, at the cost of variance and an honest error bar.

Everything below assumes the sibling 2-material page, `wl-noise-aware-mmd/docs/calibration_comparison.md`,
for the slots the two methods share. **The 3-material case is not the 2-material case with one more
anchor**, and §3 is why.

---

## 1. Answer this before touching any coefficient

**How many energies, and where do they sit?** Not "how many" alone — *where*. The lipid and protein
directions in HU space are nearly anti-parallel, and the whole difficulty is how nearly:

| VMI set | $\operatorname{cond}(G)$ | angle(lipid, protein) |
|---|---|---|
| 40 / 70 keV | **4.76** | 154.74° |
| 40 / 70 / 150 keV | **4.32** | — |
| 70 / 150 keV (what ships) | 16.86 | 169.03° |
| 70 / 100 / 150 keV | 20.22 | 170.65° |
| 70 / 100 keV | 24.02 | — |

**A third energy in the middle does not help — it hurts.** Adding 100 keV to 70/150 moves
$\operatorname{cond}(G)$ from 16.86 to 20.22, because 100 keV is nearly a linear combination of the
other two: all three sit in the Compton-dominated regime, where every soft tissue has nearly the
same energy dependence. The material-discriminating signal is photoelectric, $\propto 1/E^3$, so it
lives at **low** keV. Going from 70/150 to 40/70 is worth a factor of 3.5 in conditioning; going
from 70/150 to 70/100/150 is worth −20 %.

This corrects a note in the project history claiming that patient patient_B's 70/100/150 keV VMI set
"makes W/L/P well-conditioned". It does not. If the new scanner can synthesise a 40–50 keV VMI, that
is the single highest-value thing about it for this method.

**What is $f_p$ for?** At 70/150 keV, per-voxel $f_p$ is not a spectral measurement. The spectral
difference $D = \mathrm{HU}_{150} - \mathrm{HU}_{70}$ modulation that encodes $f_p$ is $\approx 5.3$
HU against a per-voxel $\sigma_D \approx 35$ HU — SNR $\approx 0.15$. Measured on adipose rods,
$f_p$ tracks the *mean* HU ($R^2 \approx 0.46$), not $D$ ($R^2 \approx 0.006$, slope wrong-signed):
it is a lipid-displacement surrogate recovered by $\sqrt N$ over an ROI, not a per-voxel read. Port
the model only if you want ROI-level $f_p$. If you want per-voxel protein maps, you need §1's low
keV, not a better estimator.

---

## 2. The inventory

### Class A — physics. Computable, no calibration, transfers as *a starting value only*

| what | value in this model | note |
|---|---|---|
| volume additivity ⇒ the mixing line | — | the model itself; transfers unconditionally |
| NIST endpoints `[endpoints_hu]` | water (0,0), lipid (−111.69, −81.21), protein (270.58, 290.10) | assumes a **quantitative** VMI — see Class C |

The trap: vendor VMI synthesis is not the ideal monoenergetic map. In the sibling 4-material work the
iodine 150 keV endpoint had to move 1658 → 1945 HU (+17 %) to match a real NAEOTOM. Treat the NIST
values as a prior, not a measurement.

### Class B — free. Measured from the patient's own image, no phantom, no extra scan

| what | key | how |
|---|---|---|
| σ ladder, low channel | `noise.sigma_quad_low` | within-ROI std over several uniform ROIs (subcutaneous fat, liver, blood pool); fit the portable affine form $\sigma(\mathrm{HU}) = a\,\mathrm{HU} + b$ |
| σ ladder, high channel | `noise.sigma_quad_high` | same |
| inter-energy correlation ρ | `noise.rho` | correlation of the paired within-ROI residuals |
| noise correlation length ($n_{\text{eff}} = N/2.1$) | — | lag-1 autocorrelation of a uniform region |

**ρ must be re-measured, never inherited.** This sim gives ρ = 0.787; a real NAEOTOM 70/150 pair
measured **0.43**. ρ fingerprints the acquisition architecture — whether the two channels came from
one basis decomposition or two independent scans.

### Class C — the anchors. Irreducible, and the reason §3 exists

| anchor | needed for | cheap source | verdict |
|---|---|---|---|
| water | both | **free** — vendor water calibration makes water ≡ 0 intrinsic | works |
| lipid | both | patient's own subcutaneous fat ROI | works, with a caveat |
| **protein** | 3-material only | *there is no tissue anchor* | **see §3** |

### Class D — needs a designed rod set with known composition. Impossible on a patient

| what | count | why it cannot be inherited |
|---|---|---|
| `poly2.cw`, `.cl`, `.cp` | 18 | fits *this chain's* residual non-ideality: beam-hardening bend, VMI synthesis bias, recon kernel |
| `poly2.cl_affine` | 3 | same, for the integrated-HU channel |
| `noise.bias_hu` | 2 | recon-vs-theory offset, per-scanner |
| `tv.lambda` | 1 | golden-section against per-voxel RMSE vs ground truth |
| `tv.lambda_model.coeff` | 3 | same; already `default = false` |

The cost of freezing them across a spectral shift is measured, in the sibling 4-material repo:
held-out CCC ($f_l$/$f_p$) is **0.679 / 0.719 both-frozen** against **0.969 / 0.982
both-recalibrated**. A frozen surface loses ~0.3 CCC.

### Class E — transfers as a form, verify the numbers

`gate.soft_hu_lo/hi` = (−300, 250). The window is a form that transfers; confirm it still excludes
iodine and calcium on your scan. On a contrast-enhanced CCTA the 70 keV iodine peak reached
+2301 HU.

---

## 3. Why WLP is not WL-with-one-more-anchor

Two independent walls. Both were measured, not argued.

### 3.1 There is no protein anchor in a patient

The 2-material case works self-calibrated because subcutaneous fat *is* a usable lipid anchor. The
3-material case has no counterpart, because **no tissue is mostly protein**. The obvious candidate,
muscle, does not merely sit far from the protein vertex — it lands **outside the W/L/P triangle
entirely**:

| ROI | HU (70, 150) | $f_w$ | $f_l$ | $f_p$ | |
|---|---|---|---|---|---|
| theoretical ICRU muscle | (43.1, 40.6) | +1.046 | −0.145 | +0.099 | outside |
| measured muscle, patient patient_A | (53.6, 41.3) | +1.395 | −0.419 | +0.025 | outside |
| theoretical adipose | (−103.4, −79.6) | +0.236 | +0.812 | −0.047 | ~edge |
| measured subcutaneous fat, patient_A | (−104.1, −81.1) | +0.266 | +0.792 | −0.058 | ~edge |

The *theoretical* muscle row is the important one: this is not measurement error. Muscle carries K,
P, S and Na that a water/lipid/protein basis cannot represent, so the model itself places it off the
simplex. Anchoring the protein vertex on a point that reads $f_l = -0.145$ would propagate that
inconsistency into every fraction.

Adipose is only just usable in the other direction — it reads $f_p \approx -0.05$, i.e. slightly
below the water–lipid edge, which is why the phantom's fat ring renders at ~0.8 lipid rather than
1.0.

**So: the protein endpoint must come from a physical rod. There is no patient-only route.**

### 3.2 You cannot swap `poly2` for the analytic inverse

For the 2-material method the escape from Class D is to drop the fitted surface and use the analytic
lever rule, which needs only the two endpoints. **That escape is not available here.** Applying the
ideal $G^{-1}$ to real adipose rods:

$$
f_p = -0.0262\,\mathrm{HU}_{40} + 0.0284\,\mathrm{HU}_{70} + 0.125
$$

is **exact on the pure anchors** ($R^2 = 1.00$ — they define $G$) and **fails on adipose**: it
predicts $f_p \approx 0.54$ where the truth is 0.027, $R^2 = -528$. The mechanism is the whole
problem in one sentence — the beam-hardening bend pushes real rods off the ideal plane, and because
the protein axis is thin (§1's 169°), an off-plane displacement is amplified into spurious protein.

`poly2` exists precisely to absorb that bend. Removing it does not simplify the calibration; it
removes the correction that makes 3-material work at all.

---

## 4. The recipe, by what you are willing to scan

### Tier 0 — patient only, no phantom

**You cannot run WLP.** Both walls of §3 bite: no protein anchor, and no way to fit the bend
correction. Run the 2-material W/L model instead — it is fully self-calibratable (water free, lipid
from subcutaneous fat, σ and ρ from the patient's own uniform tissue) and, at 70/150 keV, it is also
*more accurate*: measured subcutaneous-fat $\sigma(f_l) \approx 0.09$ for 2-material against 0.25 for
3-material, 2.7× worse.

This is the honest default for a real human scan on a 2-VMI system.

### Tier 1 — one phantom scan on the patient protocol (the minimum for WLP)

| step | what | effort |
|---|---|---|
| 1 | Scan a rod set spanning W/L/P on the **same protocol** as the patients | one scan |
| 2 | Refit `poly2` cw/cl/cp on the rod ROI means | least squares, 18 coefficients |
| 3 | Re-measure σ ladders and ρ — from the rods *or* from the patients | free |
| 4 | Refit λ, or skip it | see below |
| 5 | Verify against §2.5's falsifiability check: recon-vs-theory per rod | should be within a few HU |

Steps 3–5 are cheap. Step 1 is the whole cost, and it is unavoidable — but note it is *one scan*,
not per-patient. The rods must span the composition range you will deploy over, because a
calibration must interpolate, never extrapolate.

For λ, ground truth is unavailable at deployment. MC-SURE was measured as the GT-free alternative on
this chain: it picks λ = 8.0 against the GT-supervised 12.12 and costs ×1.024 per-voxel RMSE — i.e.
essentially free. Or skip TV entirely and report ROI means, which is what every accuracy number in
§6 is anyway.

### Tier 2 — add a low-keV VMI

If the scanner can synthesise 40–50 keV, use it. $\operatorname{cond}(G)$ 16.86 → 4.76 is the only
change on this list that makes **per-voxel** $f_p$ meaningful rather than a $\sqrt N$ ROI quantity.
Everything in Tier 1 still applies; the rods get easier to fit, not unnecessary.

---

## 5. Relative or absolute, and when it matters

With subcutaneous fat as the lipid anchor the output is a **fat-referenced relative** fraction
(0 = adipose, 1 = water), because subcutaneous fat is ~80–90 % lipid, not pure triglyceride. With
the NIST pure-lipid anchor it is **absolute** and cross-patient comparable, but you are assuming a
quantitative recon.

The measured gap between the two anchors is **7.6 HU at 70 keV and ≈0 at 150 keV**, and swapping
them is a near-global **affine shift** — the $\Delta f_l$ map is smooth, not reshaped, so the
gradient structure survives.

Which one you need follows from the measurand:

- **A difference** — healthy vs diseased pericoronary fat, the 5 HU FAI question of §6.1 — is
  immune. The anchor error is common-mode across the two groups and cancels, the same argument
  Step 1a makes for $E_{\text{eff}}$.
- **An absolute $f_l$** quoted per patient is not. Pin the anchor first.

Note also that endpoint accuracy matters most in the **low** channel: water/lipid contrast is
111.7 HU at 70 keV but only 81.2 HU at 150 keV, and the separation degrades further as energy rises.

---

## 6. One-line summary

Class B is free, Class C costs three ROIs of which the third does not exist in a patient, and
Class D cannot be inherited or replaced by analysis. **On a 2-VMI real scanner: run 2-material.
For 3-material, budget one phantom scan on the patient protocol — and if you get to choose the VMI
energies, choose a low one, not a middle one.**

## 7. Reproducing the numbers on this page

Conditioning, angles and the anchor decompositions come from the endpoints in
`wlp_model_70_150.toml` `[endpoints_hu]` and `BS.XA` material tables; the script that produced them
reproduces this document's own $\operatorname{cond}(G) = 16.86$, 169.03° and adipose
$(f_w, f_l, f_p) = (0.24, 0.81, -0.05)$ as a check. The $R^2 = -528$ ideal-$G^{-1}$ result and the
$f_p$-vs-$D$ SNR are from the `qrm_wlp_noise_mmd` calibration rods; the frozen-vs-recalibrated CCC
controls are from `wlpi-decomposition/scratch/phase3_transfer.jl`; ρ = 0.43 and the muscle and
subcutaneous-fat ROI values are from NAEOTOM patient patient_A.
