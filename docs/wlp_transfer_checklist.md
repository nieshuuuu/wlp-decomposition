# Moving the WLP model to a new CT — what must be re-measured, and what cannot be

`wlp_decomposition_math.md` §8 says the recipe transfers and none of the numbers do. That is true
but not actionable. This page is the actionable version: every number in `wlp_model_70_150.toml`,
classified by **which slot it enters**, because that — not how hard it is to measure — decides
whether getting it wrong costs you bias or only variance.

**Two things must be re-measured, and they multiply.** They are not alternatives:

$$
\sigma_f^2 \;=\; \nabla f^{\mathsf T}\,\Sigma\,\nabla f ,
\qquad
\nabla f = \text{rows of } Q^{-1} \ \ (\text{endpoints}),
\qquad
\Sigma = \begin{pmatrix}\sigma_{70}^2 & \rho\sigma_{70}\sigma_{150}\\ \rho\sigma_{70}\sigma_{150} & \sigma_{150}^2\end{pmatrix} .
$$

- **The endpoints** $Q$ set *where the answer lands* — and, through $\nabla f = Q^{-1}$, how steeply
  HU error converts into fraction error. Getting them wrong is a first-order **bias** that does not
  average away.
- **The noise model** $\Sigma$ sets *how big that HU error is*. It is what makes this a
  **noise-aware** decomposition: $\sigma_f$ is the reported error bar, $w = 1/\sigma_f^2$ is the TV
  data weight, and $\Sigma$ is the Mahalanobis metric for the out-of-triangle MLE of §5.3.

Neither is optional. What differs is **what you need in order to measure them**: the endpoints
require regions of *known composition*; $\Sigma$ requires only *uniform* regions, so it comes free
off the patient's own images. Cheap to obtain is not the same as unimportant — an earlier revision
of this page called $\Sigma$ "free" in a way that read as "skippable". It is not.

Everything below assumes the sibling 2-material page, `wl-noise-aware-mmd/docs/calibration_comparison.md`,
for the slots the two methods share.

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

### Class B — **required**, and obtainable without any known composition

| what | key | how |
|---|---|---|
| σ ladder, low channel | `noise.sigma_quad_low` | within-ROI std over several uniform ROIs (subcutaneous fat, liver, blood pool); fit the portable affine form $\sigma(\mathrm{HU}) = a\,\mathrm{HU} + b$ |
| σ ladder, high channel | `noise.sigma_quad_high` | same |
| inter-energy correlation ρ | `noise.rho` | correlation of the paired within-ROI residuals |
| noise correlation length ($n_{\text{eff}} = N/2.1$) | — | lag-1 autocorrelation of a uniform region |

These are the most protocol-sensitive numbers in the model and they change a lot:
$\sigma_{70}$ is 9.7 HU here against ~13 HU on a real NAEOTOM ME70 at 0.8 mm, and **ρ is 0.787 here
against a measured 0.43** on a real 70/150 pair. ρ fingerprints the acquisition architecture —
whether the two channels came from one basis decomposition or two independent scans — so it never
transfers.

**Where Σ changes the answer, not just the error bar.** Three places, all on the delivered path:

1. $\sigma_f$ is the per-voxel error bar you report — via (16), $\sigma_{f_l} = 0.196$ and
   $\sigma_{f_p} = 0.046$ on this chain, which the observed within-core scatter reproduces to 7 %.
2. $w = 1/\sigma_f^2$ is the TV data weight, so Σ decides how hard each voxel resists smoothing.
   Measured consequence: the σ-weighted TV moves the ROI $f_l$ RMSE by ×1.25 against the raw decode.
3. Σ is the metric for the out-of-triangle MLE projection (§5.3) — a different Σ projects
   infeasible ROI means somewhere else.

Everything in §6.1's detectability calculation is built on $\sigma_{f_l}$, $\sigma_{f_p}$ and
$n_{\text{eff}}$. Without Σ there is no error bar, hence no detection limit, hence no answer to
"can it see 5 HU" on the new scanner.

### Class C — the endpoints. **4 numbers, measured from rods** — this is the calibration

| endpoint | this chain | needs |
|---|---|---|
| water | (0, 0) — **free**, vendor water calibration makes it intrinsic | nothing |
| lipid $q_l$ | (−111.76, −76.76) | known-composition rods |
| protein $q_p$ | (257.74, 280.07) | known-composition rods |

An endpoint is a spectrum average $\int h(E)\,\mu(E)\,\mathrm dE$ and the effective $h(E)$ is not
monoenergetic, so these are *not* the NIST values and cannot be computed — only measured. See §3.

### Class D — the `poly2` surface. Almost entirely redundant with Class C

| what | count | status |
|---|---|---|
| `poly2.cw`, `.cl`, `.cp` | 18 | **≈ $Q^{-1}$ re-derived**; see §3.2 — buys ~10 % scatter over the 4 endpoint numbers |
| `poly2.cl_affine` | 3 | integrated-HU channel |
| `noise.bias_hu` | 2 | recon-vs-theory offset, diagnostic |
| `tv.lambda` | 1 | GT-supervised; MC-SURE substitutes at ×1.024, or skip TV |
| `tv.lambda_model.coeff` | 3 | already `default = false` |

Freezing the *surface* across a spectral shift is measured in the sibling 4-material repo: held-out
CCC ($f_l$/$f_p$) is **0.679 / 0.719 both-frozen** against **0.969 / 0.982 both-recalibrated**. But
§3.2 shows what actually has to move is the 4 endpoints inside it, not 18 free coefficients.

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

### 3.2 What actually moves between scanners is the **effective endpoints**

Equation (1) defines an endpoint as a spectrum average $\int h(E)\,\mu(E)\,\mathrm dE$. The effective
$h(E)$ is not monoenergetic — residual beam hardening, the vendor's VMI synthesis, the recon kernel
— so the endpoints a scanner *realises* differ from the NIST ones. Fitting them directly from the 52
rods, $m = f_l q_l + f_p q_p$ with no intercept (water is 0 by the vendor calibration):

| | lipid | protein | $\operatorname{cond}$ |
|---|---|---|---|
| NIST | (−111.69, −81.21) | (270.58, 290.10) | 16.86 |
| **effective, this chain** | **(−111.76, −76.76)** | **(257.74, 280.07)** | 14.10 |
| shift | (−0.07, **+4.45**) | (**−12.84**, **−10.02**) | |

**The shift is anisotropic.** Lipid barely moves at 70 keV but +4.45 HU at 150; protein moves
−12.8 and −10.0 HU. Each material's $\mu(E)$ has a different shape, so the same non-ideal $h(E)$
displaces each endpoint differently. No scalar gain and no per-channel affine correction can
represent this — an earlier revision of this page proposed exactly that, fitting
$\mathrm{recon} = g\cdot\mathrm{theory}+b$, and it was a statistical patch on the wrong object.

That the endpoints are the whole story is checkable against `poly2` itself, whose linear part should
then be $Q^{-1}$:

| | `poly2` fitted | $Q^{-1}$, effective | $G^{-1}$, NIST |
|---|---|---|---|
| $f_l$ row | (−0.02424, +0.02265) | **(−0.02432, +0.02238)** | (−0.02782, +0.02595) |
| $f_p$ row | (−0.00632, +0.00944) | **(−0.00666, +0.00970)** | (−0.00779, +0.01071)|

`poly2` reproduces $Q^{-1}$ to three decimals and misses the NIST $G^{-1}$ by ~15 %. **The 18
coefficients are, to leading order, re-deriving 4 endpoint numbers.** §5.1 said as much — "the
surface is nearly the linear inverse $G^{-1}$, with the curvature mopping up second-order recon
nonlinearity" — the curvature terms are $O(10^{-5})$.

Scored on the 129 physiological held-out ROIs, pool-then-decode:

| decoder | numbers fitted | $f_l$ RMSE / bias | $f_p$ RMSE / bias |
|---|---|---|---|
| `poly2` | 18 | 0.0213 / +0.0093 | 0.0052 / −0.0004 |
| **$Q^{-1}$, effective endpoints** | **4** | **0.0238 / +0.0139** | **0.0055 / −0.0011** |
| $G^{-1}$, NIST endpoints | 0 | 0.1115 / +0.1082 | 0.0373 / **+0.0362** |

Four measured numbers recover the 18-coefficient surface to within 10 % on $f_l$ and 6 % on $f_p$.
Using NIST endpoints unmeasured leaves an $f_p$ bias of +0.036 against a true mean of 0.032 — larger
than the signal, which is the same failure the `qrm_wlp` rods showed as $R^2 = -528$ for the ideal
$G^{-1}$.

**So the calibration is: measure $q_l$ and $q_p$ on the new scanner.** Not a correction, not a
surface — the endpoints themselves, which is what `calibration_comparison.md` §1 slot 2 has said all
along.

---

## 4. The recipe — two measurements, in this order

### Step 1 — the noise model Σ. From the patient images, no phantom

| | how |
|---|---|
| $\sigma_{70}(\mathrm{HU})$, $\sigma_{150}(\mathrm{HU})$ | within-ROI standard deviation over several *uniform* regions at different HU levels — subcutaneous fat, liver, blood pool — then fit $\sigma = a\,\mathrm{HU}+b$ per channel |
| ρ | correlation of the paired within-ROI residuals between the two channels |
| $n_{\text{eff}}$ divisor | lag-1 autocorrelation of a uniform region |

No known composition is needed, so this costs nothing beyond the patient scans you already have. It
is also the part that moves most between protocols, and it is what makes the method
noise-*aware*: it produces $\sigma_f$, the TV weight $w = 1/\sigma_f^2$, and the §5.3 metric.

### Step 2 — the endpoints $q_l$, $q_p$. Needs known composition

| | how |
|---|---|
| $q_l$, $q_p$ | scan rods of known W/L/P composition on the patient protocol; solve $m = f_l q_l + f_p q_p$ per channel by least squares — **4 numbers**, no intercept |
| water | nothing to do — (0, 0) by the vendor water calibration |

Two rods suffice in principle (two unknowns per channel); more is steadier. They must span the
**protein direction** — rods sitting only on the water–lipid edge pin $q_l$ well and extrapolate
$q_p$, which is where the 169° sliver of §1 does its damage.

### Then

Decode $\theta = Q^{-1}m$, $f_w = 1-f_l-f_p$; propagate $\sigma_f$ through (16) using Step 1's Σ;
either weight the TV by $w = 1/\sigma_f^2$ or skip TV and report ROI means. Verify against §2.5's
falsifiability check — recon-vs-theory per rod should be within a few HU.

For λ there is no ground truth at deployment. MC-SURE was measured as the GT-free alternative on
this chain: it picks λ = 8.0 against the GT-supervised 12.12 at ×1.024 per-voxel RMSE — essentially
free. Or skip TV entirely, which is what every accuracy number in §6 does anyway.

### If you cannot scan rods

Water is still (0, 0) and subcutaneous fat can stand in for $q_l$. $q_p$ then stays theoretical,
which costs little *directly* — §3.1 shows $f_l$ is algebraically immune and $f_p$ moves only by
$\epsilon f_p$ — but you lose the anisotropic part of the endpoint shift, which is largest exactly
on protein (−12.8, −10.0 HU on this chain). Expect $f_p$ to carry a bias of order its own mean:
quote it as a *relative* change between groups on one protocol, never as an absolute composition.
$f_l$ is fine.

If $f_p$ is not the point of the study, prefer the 2-material W/L model outright — fully
self-calibratable and, at 70/150 keV, more accurate where they overlap: measured subcutaneous-fat
$\sigma(f_l) \approx 0.09$ against 0.25 for 3-material.


### If you get to choose the VMI energies

Take a low one. $\operatorname{cond}(G)$ 16.86 → 4.76 at 40/70 keV is the only change on this list
that makes **per-voxel** $f_p$ meaningful rather than a $\sqrt N$ ROI quantity. Both steps above
still apply — the rods get easier to fit, not unnecessary.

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

Two measurements, and they multiply through $\sigma_f^2 = \nabla f^{\mathsf T}\Sigma\nabla f$:

1. **Σ — the noise model.** $\sigma_{70}$, $\sigma_{150}$, ρ, from *uniform* regions of the patient's
   own images. No known composition, so no phantom. This is the most protocol-sensitive part of the
   model (ρ 0.787 here vs 0.43 on a real NAEOTOM) and it is what makes the method noise-aware: it
   sets the error bar, the TV weight, and the out-of-triangle metric.
2. **$Q$ — the endpoints.** $q_l$ and $q_p$, 4 numbers, from rods of *known composition*. An
   endpoint is a spectrum average, so it cannot be computed for a new scanner, only measured — and
   its shift is anisotropic, so no gain or offset correction substitutes.

Then $\theta = Q^{-1}m$. The 18 `poly2` coefficients are re-deriving those same 4 endpoint numbers
and can be dropped for ~10 % scatter. And if the VMI energies are yours to choose, pick a low one.

## 7. Reproducing the numbers on this page

Conditioning, angles and the anchor decompositions come from the endpoints in
`wlp_model_70_150.toml` `[endpoints_hu]` and `BS.XA` material tables; the script that produced them
reproduces this document's own $\operatorname{cond}(G) = 16.86$, 169.03° and adipose
$(f_w, f_l, f_p) = (0.24, 0.81, -0.05)$ as a check. The $R^2 = -528$ ideal-$G^{-1}$ result and the
$f_p$-vs-$D$ SNR are from the `qrm_wlp_noise_mmd` calibration rods; the frozen-vs-recalibrated CCC
controls are from `wlpi-decomposition/scratch/phase3_transfer.jl`; ρ = 0.43 and the muscle and
subcutaneous-fat ROI values are from NAEOTOM patient patient_A.
