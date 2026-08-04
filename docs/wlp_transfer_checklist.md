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

### Class C — the endpoints. All three can stay theoretical

| endpoint | source | verdict |
|---|---|---|
| water | **free** — vendor water calibration makes water ≡ 0 intrinsic | works |
| lipid | NIST, or the patient's own subcutaneous fat ROI | works; the choice is relative-vs-absolute, §5 |
| protein | **NIST — keep it** | §3.1: $f_l$ is exactly immune, $f_p$ error is $\epsilon f_p$ |

### Class D — the data-side correction. Needs known-composition references, but far fewer than the model stores

| what | count | status |
|---|---|---|
| gain + offset per channel | **4** | **the irreducible fit** — §3.2 |
| `poly2.cw`, `.cl`, `.cp` | 18 | *optional refinement* over the 4 above: 1.6× less $f_p$ scatter, not less bias |
| `poly2.cl_affine` | 3 | same, for the integrated-HU channel |
| `noise.bias_hu` | 2 | the offset half of the 4, stored separately |
| `tv.lambda` | 1 | GT-supervised; MC-SURE substitutes at ×1.024, or skip TV |
| `tv.lambda_model.coeff` | 3 | already `default = false` |

The cost of freezing the *surface* across a spectral shift is measured, in the sibling 4-material
repo: held-out CCC ($f_l$/$f_p$) is **0.679 / 0.719 both-frozen** against **0.969 / 0.982
both-recalibrated**. Freezing loses ~0.3 CCC — which is the argument for refitting *something*, not
for refitting all 18.

### Class E — transfers as a form, verify the numbers

`gate.soft_hu_lo/hi` = (−300, 250). The window is a form that transfers; confirm it still excludes
iodine and calcium on your scan. On a contrast-enhanced CCTA the 70 keV iodine peak reached
+2301 HU.

---

## 3. Why WLP is not WL-with-one-more-anchor

Not because the protein *endpoint* is unavailable — it is theoretical and that is fine. The
measurements below locate the real constraint one step downstream.

### 3.1 The theoretical protein endpoint is fine. Use it.

Perturbing $p_p$ by a relative error $\epsilon$ shifts the recovered fractions by

$$
\begin{bmatrix}\Delta f_l \\ \Delta f_p\end{bmatrix}
= -f_p\,G^{-1}\,\delta ,
\qquad \delta = \epsilon\,p_p
\quad\Longrightarrow\quad
\Delta f_l = 0,\quad \Delta f_p = -\epsilon f_p ,
$$

because a pure rescaling of $p_p$ lies along the protein column of $G$, so $G^{-1}\delta =
\epsilon\,[0,\,1]^{\mathsf T}$ exactly. Two consequences, both confirmed numerically:

- **$f_l$ is completely immune** to a protein-endpoint scale error (computed $\Delta f_l < 10^{-5}$
  for errors up to 20 %).
- **$f_p$ error is proportional to $f_p$ itself.** In adipose ($f_p \approx 0.03$), a 20 % endpoint
  error costs $\Delta f_p = 0.006$; a 10 % error costs 0.003 — at or below the delivered RMSE of
  0.0053. Even at $f_p = 0.15$ a 10 % error costs 0.015.

An endpoint you never measure is therefore *not* the problem. This corrects an earlier revision of
this page, which argued from a muscle ROI that "there is no protein anchor in a patient". That
argument was aimed at a proposal nobody made — the shipped model already takes $p_p = (270.58,
290.10)$ from NIST and never measured a protein rod on any scanner.

What the muscle numbers *do* establish is narrower and still useful: muscle is not a valid
known-composition point, because the W/L/P basis cannot represent it at all.

| ROI | HU (70, 150) | $f_w$ | $f_l$ | $f_p$ | |
|---|---|---|---|---|---|
| theoretical ICRU muscle | (43.1, 40.6) | +1.046 | −0.145 | +0.099 | outside |
| measured muscle, patient patient_A | (53.6, 41.3) | +1.395 | −0.419 | +0.025 | outside |
| theoretical adipose | (−103.4, −79.6) | +0.236 | +0.812 | −0.047 | ~edge |
| measured subcutaneous fat, patient_A | (−104.1, −81.1) | +0.266 | +0.792 | −0.058 | ~edge |

The *theoretical* muscle row is the important one: this is not measurement error. Muscle carries K,
P, S and Na that a water/lipid/protein basis cannot represent, so the model itself places it off the
simplex. It cannot serve as a known-composition reference for anything.

Adipose is only just usable in the other direction — it reads $f_p \approx -0.05$, i.e. slightly
below the water–lipid edge, which is why the phantom's fat ring renders at ~0.8 lipid rather than
1.0.

### 3.2 The real constraint is the **data-side** correction, and it is cheap

The recovered HU of a known mixture is not its ideal mixture HU. Fitting
$\mathrm{recon} = g\cdot\mathrm{theory} + b$ per channel over the 52 calibration rods gives

$$
g_{70} = 0.9754,\ b_{70} = -2.68\ \mathrm{HU}
\qquad
g_{150} = 0.9592,\ b_{150} = +0.60\ \mathrm{HU} ,
$$

i.e. a 2.5–4 % gain error plus a couple of HU of offset. No choice of endpoints fixes this, because
it is a property of the data, not of the basis. And it is *amplified*: a data-side offset propagates
as $\Delta\theta = G^{-1}\Delta m$, with **no $f_p$ suppression** —

| $\Delta m$ (HU) | $\Delta f_l$ | $\Delta f_p$ |
|---|---|---|
| $(-2.26, +0.51)$ — this chain's measured bias | +0.076 | +0.023 |
| $(-1.00, 0)$ | +0.028 | +0.008 |
| $(0, +1.00)$ | +0.026 | +0.011 |

One HU of uncorrected offset costs 0.008–0.011 in $f_p$, against a physiological $f_p$ whose whole
mean is 0.032. **That** is the wall, and it is about the data, not the endpoints.

Decoding the 129 physiological held-out ROIs (pool-then-decode, identical inputs) shows exactly what
each correction buys:

| decoder | numbers fitted | $f_l$ RMSE / bias | $f_p$ RMSE / bias |
|---|---|---|---|
| **A** `poly2` (ships) | 18 | 0.0213 / +0.0093 | **0.0052** / −0.0004 |
| **B** analytic, theoretical only | **0** | 0.1115 / +0.1082 | 0.0373 / **+0.0362** |
| **C** + constant offset | 2 | 0.0416 / +0.0320 | 0.0158 / +0.0131 |
| **E** + affine, 2 anchors on the W–L edge | 4 | 0.0454 / −0.0352 | 0.0170 / −0.0141 |
| **F** + affine, 3 anchors incl. one protein-bearing | 4 | 0.0265 / −0.0126 | **0.0085** / −0.0046 |
| **D** + affine, all 52 rods | 4 | 0.0298 / +0.0145 | 0.0077 / +0.0003 |

Read three things off it:

1. **Zero-fit is not viable.** B's $f_p$ bias is +0.0362 against a true mean of 0.0319 — the bias
   exceeds the signal. This is the same failure the `qrm_wlp` rods showed as $R^2 = -528$ for the
   ideal $G^{-1}$; the mechanism is the gain error above, amplified by the 169° protein axis.
2. **You do not need 18 coefficients.** An affine correction — 4 numbers — reaches $f_p$ RMSE
   0.0077–0.0085 against `poly2`'s 0.0052. That is 1.5×, on a quantity whose own spread is 0.029.
   `poly2` buys scatter, not correctness: D is *unbiased* (+0.0003).
3. **The anchors must span the protein direction.** Two anchors on the water–lipid edge (E — the
   pair a patient actually offers) leave $f_p$ bias −0.0141, still 44 % of the mean signal. Adding
   **one** protein-bearing known point (F) halves the RMSE and cuts the bias to −0.0046, essentially
   matching the full 52-rod fit.

So the irreducible requirement is not a protein *endpoint* and not a designed rod *set*. It is **one
protein-bearing point of known composition**, which a patient cannot supply — muscle being
disqualified by §3.1's table.

---

## 4. The recipe, by what you are willing to scan

### Tier 0 — patient only, no phantom

Runnable, with a stated bias. Water is free (vendor calibration), subcutaneous fat gives the lipid
anchor, $p_p$ is theoretical, and σ/ρ come from the patient's own uniform tissue. That is decoder
**E**: $f_l$ RMSE 0.045, $f_p$ RMSE 0.017 with a −0.014 bias. Usable for $f_l$; for $f_p$ the bias
is 44 % of the physiological mean, so quote $f_p$ only as a *relative* change between groups on the
same protocol, never as an absolute composition.

If $f_p$ is not the point, prefer the 2-material W/L model outright — it is fully self-calibratable
and, at 70/150 keV, more accurate where they overlap: measured subcutaneous-fat $\sigma(f_l)
\approx 0.09$ for 2-material against 0.25 for 3-material.

### Tier 1 — one protein-bearing reference (the cheap fix, and the recommended one)

| step | what | effort |
|---|---|---|
| 1 | Scan **three** known-composition references on the patient protocol: water, a lipid, and **one protein-bearing** | one scan, three rods |
| 2 | Fit the affine correction $\mathrm{recon} = g\cdot\mathrm{theory} + b$ per channel | 4 numbers, least squares |
| 3 | Keep the theoretical endpoints unchanged | free |
| 4 | Re-measure σ ladders and ρ — from the rods *or* the patients | free |
| 5 | Refit λ, or skip it | see below |

This is decoder **F**: $f_p$ RMSE 0.0085, bias −0.0046 — within 1.6× of the 18-coefficient surface,
from three rods and four fitted numbers. **The third rod is the whole point**; two rods on the
water–lipid edge (Tier 0) leave three times the bias.

### Tier 1b — a full rod set, if you want `poly2` back

Scanning a set spanning the triangle and refitting all 18 coefficients recovers $f_p$ RMSE 0.0052.
That is a 1.6× scatter improvement over Tier 1 for substantially more phantom work; take it only if
per-ROI $f_p$ scatter is what limits your study. Verify either tier against §2.5's falsifiability
check — recon-vs-theory per rod should be within a few HU.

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

**Keep the theoretical endpoints — all three, protein included.** What does not transfer is the
data-side gain/offset, and that needs three known-composition references, one of which must carry
protein. Four fitted numbers get you within 1.6× of the shipped 18-coefficient surface, and
*unbiased*; the surface only buys scatter. Patient-only is runnable for $f_l$ but leaves $f_p$
biased by ~44 % of its own mean. And if the VMI energies are yours to choose, pick a low one, not a
middle one.

## 7. Reproducing the numbers on this page

Conditioning, angles and the anchor decompositions come from the endpoints in
`wlp_model_70_150.toml` `[endpoints_hu]` and `BS.XA` material tables; the script that produced them
reproduces this document's own $\operatorname{cond}(G) = 16.86$, 169.03° and adipose
$(f_w, f_l, f_p) = (0.24, 0.81, -0.05)$ as a check. The $R^2 = -528$ ideal-$G^{-1}$ result and the
$f_p$-vs-$D$ SNR are from the `qrm_wlp_noise_mmd` calibration rods; the frozen-vs-recalibrated CCC
controls are from `wlpi-decomposition/scratch/phase3_transfer.jl`; ρ = 0.43 and the muscle and
subcutaneous-fat ROI values are from NAEOTOM patient patient_A.
