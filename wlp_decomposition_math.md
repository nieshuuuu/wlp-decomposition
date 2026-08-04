# Water–lipid–protein decomposition on a QRM-thorax — the method, step by step

This is the math behind `wlp_decomposition.jl`: recover the **volumetric fractions**
$(f_w, f_l, f_p)$ of water/lipid/protein mixtures, per voxel and per region, from a dual-energy
CT scan synthesized to two virtual monoenergetic images (VMI) at **70 and 150 keV**. Everything
is simulated — a stadium QRM-thorax phantom, `BasisSimulator.jl` v0.8.0 forward physics, and the
inverse — so ground truth is exact and every number below is reproducible from the cached sims
(§9). The one external data file is a Woodard-1986 adipose table, which supplies the physiological
composition band that one of the two held-out test sets is drawn from (§4).

The notebook delivers **three** estimators, not one, because a fat measurement has three
different failure modes and each estimator answers one of them:

1. a **per-voxel calibration decode** $f=\mathrm{surf}(\mathrm{HU}_{70},\mathrm{HU}_{150})$ for
   point composition accuracy (§5.1);
2. a **boundary-agnostic map** — the per-voxel decode cleaned by a $\sigma_f$-weighted
   edge-preserving Huber-TV, using no ground-truth boundary because real fat gives you none
   (§5.4);
3. an **integrated-HU** (mass-conservation) estimator for the *total* lipid of a small object,
   which the object-extent measure under-reports when partial volume smears fat past its visible
   edge (§5.5).

A voxel whose noisy decode lands *outside* the composition triangle is handled by a noise-ellipse
maximum-likelihood projection (§5.3), applied at the pooled-ROI level.


> **Reproducibility gate.** The recon must be quantitative before any decode is trustworthy: on
> the 52 calibration ROIs the reconstructed HU matches the theoretical linear-mixture HU to a mean
> of **−2.3 HU at 70 keV** and **+0.5 HU at 150 keV** (|max| < 5 HU; see (5), §2.5). This requires
> BasisSimulator **v0.8.0 with the `:dd_fast` projector**, a **wide bowtie-free geometry** (1300
> detector columns ≈ 415 mm scan FOV, `bowtie=:none`) so the 350 mm fat ring is not truncated,
> and **984 views** to suppress aliasing. (Scanner: source-to-isocenter 625.6 mm, source-to-detector
> 1100 mm, 1300 × 256 detector at 0.6 × 0.625 mm.) A quantitative recon is a prerequisite, not a
> given — an under-resolved or bowtie-vignetted projector compresses the non-water HU range and
> silently caps the recoverable fractions.

---

## 1. What you calibrate, once

Before the inverse runs, five things are fixed from the calibration sims. Each is a property of
*this* acquisition (spectrum, projector, recon), not of the method, so none transfer to a real
scanner unchanged — §8 is explicit about that. The five:

1. **endpoints** $p_w, p_l, p_p$ — where pure water, lipid, and protein sit in the
   $(\mathrm{HU}_{70},\mathrm{HU}_{150})$ plane. Water is $ (0,0) $ by the HU definition; lipid and
   protein are **theoretical** (NIST cross-sections; see (4), §2.2), because no real scan supplies a pure
   lipid or pure collagen rod.
2. **calibration surfaces** $c_w, c_l, c_p$ — the coefficients of three quadratics in
   $(\mathrm{HU}_{70},\mathrm{HU}_{150})$, fit by least squares on known mixtures; see (9), §5.1.
3. **noise model** $\sigma_E(\mathrm{HU})$ per energy — a convex quadratic, degenerating to
   near-constant over the soft-tissue range actually sampled; see (11), §5.2.
4. **inter-energy correlation** $\rho$ — measured from the paired within-ROI residuals; see (12), §5.2.
5. **decode-to-map regulariser** — the $\sigma_f$ weight and the Huber-TV $(\lambda,\varepsilon)$
   that turn the speckled per-voxel decode into a map (§5.4).

---

## 2. The forward model

### 2.1 A mixture is one effective material — exactly

A voxel that is volume fractions $(f_w, f_l, f_p)$ of water/lipid/protein, with pure-material
densities $\rho_w, \rho_l, \rho_p$, is built into a single `XrayAttenuation.Material` so the
simulator sees one homogeneous medium. The construction (the notebook's `wlp_material`):

$$
\rho_{\text{eff}} = \sum_v f_v\,\rho_v ,
\qquad
m_v = \frac{f_v\,\rho_v}{\rho_{\text{eff}}}\ \ (\text{mass fraction}),
\qquad
w_Z = \sum_v m_v\,w_{Z}^{(v)} ,
\qquad\qquad (1)
$$

where $w_Z^{(v)}$ is element $Z$'s mass fraction in pure material $v$. Densities used:
$\rho_w = 1.00$, $\rho_l = 0.92$, $\rho_p = 1.35\ \mathrm{g/cm^3}$ (lipid from the Paternò-2020
basis set; protein is Woodard & White 1986 soft-tissue collagen, composition
$w = \{\mathrm H\,0.066,\ \mathrm C\,0.534,\ \mathrm N\,0.170,\ \mathrm O\,0.220,\ \mathrm S\,0.010\}$).

This is not an approximation. The linear attenuation of the effective material telescopes back to
the volume-weighted sum of the pure linear attenuations, at **every** photon energy:

$$
\begin{aligned}
\mu_{\text{eff}}(E)
&= \rho_{\text{eff}} \sum_Z w_Z \Big(\tfrac{\mu}{\rho}\Big)_Z(E)
= \rho_{\text{eff}} \sum_v m_v \sum_Z w_Z^{(v)} \Big(\tfrac{\mu}{\rho}\Big)_Z(E) \\[2pt]
&= \sum_v f_v\,\rho_v \Big(\tfrac{\mu}{\rho}\Big)_v(E)
= \sum_v f_v\,\mu_v(E) .
\qquad\qquad (2)
\end{aligned}
$$

The middle step uses $\rho_{\text{eff}} m_v = f_v \rho_v$; the last uses
$\mu_v = \rho_v (\mu/\rho)_v$. So **volume fractions add linearly in $\mu$** — the fact the whole
inverse leans on.

### 2.2 The mixture HU is a barycentric point — the decomposition triangle

A VMI at energy $E$ is monoenergetic by construction, so there is no spectrum to average over:
its HU is the single-energy definition applied to $\mu_{\text{eff}}(E)$,

$$
\mathrm{HU}_{\text{mix}}(E) = 1000\,\frac{\mu_{\text{eff}}(E) - \mu_w(E)}{\mu_w(E)} .
$$

Substitute the sum of (2) and use closure $f_w + f_l + f_p = 1$ to eliminate $f_w$:

$$
\mu_{\text{eff}} - \mu_w
= f_l(\mu_l - \mu_w) + f_p(\mu_p - \mu_w)
\quad\Longrightarrow\quad
\boxed{\ \mathrm{HU}_{\text{mix}}(E) = f_l\,p_l(E) + f_p\,p_p(E)\ }
\qquad\qquad (3)
$$

with the **theoretical endpoints**

$$
p_i(E) = 1000\,\frac{\mu_i(E) - \mu_w(E)}{\mu_w(E)} ,
\qquad p_w(E) \equiv 0 .
\qquad\qquad (4)
$$

So a mixture lands at the barycentric combination $f_w\,p_w + f_l\,p_l + f_p\,p_p$ of the three
vertices — the noiseless locus is the **triangle** with corners $p_w, p_l, p_p$, and every
calibration core must fall inside it (it does; fig 1). Evaluated from NIST XCOM cross-sections at
the canonical pair:

| endpoint | $\mathrm{HU}_{70}$ | $\mathrm{HU}_{150}$ |
|---|---|---|
| water $p_w$ | 0.0 | 0.0 |
| lipid $p_l$ | **−111.7** | **−81.2** |
| protein $p_p$ | **+270.6** | **+290.1** |

(Legacy 40 keV values, kept only for the `WLP_PAIR` knob: lipid −212.7, protein +204.2 HU.)

### 2.3 The phantom

A stadium QRM-thorax built in code (PCATSim geometry), not a mask file: a
$925 \times 675$ grid at 0.4 mm/px carrying a fat-ring / muscle / lung stadium body (half-length
50 mm; nested radii lung 80, muscle 100, fat ring 125 mm), two lungs split by a mediastinal muscle
column, ribs, a spine with vertebral arch, and a **heart cavity** (radius 55 mm at image point
(185, 115) mm) that holds the material inserts. Three insert geometries share this body:

- **circular** — 13 hex-packed inserts of ø **19.9 mm**, the diameter *derived* from the recon
  pixel (0.7422 mm) so that a 2-pixel-eroded interior core is ≈ 209 mm² (radius 11 recon-px). Used
  for calibration and for the circular half of both held-out test sets.
- **sector** — the heart disk (radius 50 mm) partitioned into **8 angular × 2 radial = 16 solid
  sectors**, a deliberately different (held-out) shape.
- **size series** — a single centred fat insert at radii 4, 6, 9, 12 mm, one per sim, for the
  integrated-HU partial-volume study (§5.5).

The inserts are extruded along $z$ (the phantom is $z$-uniform), so after recon the usable slices
are near-identical denoised planes.

The stadium body itself is anatomical **scaffolding**, not scored material: the fat ring is
`BS.XA.Materials.adipose` (ICRU-44 Adipose Tissue, ρ 0.92), not the W/L/P lipid basis. Adipose is
not pure triglyceride — decomposed in the W/L/P basis it is $f_l \approx 0.81$, $f_w \approx 0.24$,
$f_p \approx -0.05$ (just outside the triangle, below the water–lipid edge). A correct map therefore
renders the ring as ~0.8 lipid, bright but not saturated; only the *scored* inserts (calibration,
circular, sector) carry known $(f_w, f_l, f_p)$ and enter any accuracy number.

![The QRM-thorax phantom, mid-slice of the 512² recon grid, in phantom-frame mm (anterior up).
Left: the calibration/test layout — 13 hex-packed ø19.9 mm inserts inside the r = 55 mm heart
cavity. Right: the held-out sector layout — 16 wedges at r ≤ 50 mm, which shares no boundary
geometry with the circular set and so tests the decode on edges it was never fit
to.](assets/fig_phantom_labels.png)

### 2.4 Simulate → basis → VMI

Each acquisition (the notebook's `run_acq`) is one dual-kVp EICT simulation reconstructed to two
VMIs:

1. **dual-kVp scan** — 80 kVp and 140 kVp tubes (mA split 0.65 / 0.35 of a 407/405 reference,
   0.5 s rotation, 2.5 mm collimation, 4.5 mm added Al), `SimOptions(fidelity=:eict, projector=:dd_fast, use_noise=true)`, on the wide bowtie-free scanner of the gate note.
2. **material basis** — a Cong water/iodine two-basis decomposition of the 80/140 sinogram pair
   (spectra resolved with `resolve_source_spectrum_full` on the *same* geometry). Lipid and protein
   have no K-edge in band, so the water/iodine basis represents them faithfully; their fitted
   iodine density is legitimately **negative** and is never clamped.
3. **FBP** — FDK reconstruction (soft filter) to 512×512×3 at 380 mm FOV, then a 3-slice
   cross-$z$ median (`zmed=1`).
4. **VMI synthesis** — `synth_vmi_2basis` evaluates the basis maps at 70 and 150 keV, giving the
   two channels $(\mathrm{HU}_{70},\mathrm{HU}_{150})$ the inverse consumes.

All statistics use **eroded ROI cores** (2-px erosion) to keep partial-volume edge voxels out of
the HU/σ measurements.

### 2.5 Forward fidelity — recon vs theory

Because (2)–(3) predict the mixture HU exactly, the simulator is falsifiable: the reconstructed
ROI-mean HU of each known-composition insert must equal $f_l p_l(E) + f_p p_p(E)$. Across all 52
calibration cores:

$$
\text{recon} - \text{theory} :\quad
\begin{cases}
70\ \text{keV}: & -2.26 \pm 1.16\ \mathrm{HU},\ |\text{max}| = 4.8 \\
150\ \text{keV}: & +0.51 \pm 1.76\ \mathrm{HU},\ |\text{max}| = 3.7
\end{cases}
\qquad\qquad (5)
$$

A residual bias of a couple of HU at 70 keV (mild beam-hardening / basis-synthesis offset) and
essentially zero at 150 keV, everywhere under 5 HU. The mixture model is linear-additive as
derived, and the recon is quantitative — so a decode built on it is measuring physics, not
artifact. (The notebook's inline warning still cites a pure-lipid "−204 vs −213 HU" figure; that
is a stale **40 keV** number from an earlier run and does not describe the 70/150 pair.)

---

## 3. Why three materials from two energies is hard

The measurement is a point $m = (\mathrm{HU}_{70},\mathrm{HU}_{150})$ in a plane; the unknown is a
point $(f_w, f_l, f_p)$ on the 2-simplex $f_w+f_l+f_p=1$ — also two free coordinates. Writing the
water-referenced problem with $\theta = (f_l, f_p)$,

$$
m - p_w = G\,\theta \pm \sigma ,
\qquad
G = \big[\,p_l - p_w \ \big|\ p_p - p_w\,\big]
= \begin{pmatrix} p_l(70) & p_p(70) \\ p_l(150) & p_p(150) \end{pmatrix} ,
\qquad\qquad (6)
$$

is a **square** $2\times2$ system: exactly determined, no spare equation. There is no residual to
test, no way to detect a voxel that is not a WLP mixture, and — critically — noise passes straight
through the inverse $G^{-1}$ with no averaging. Adding protein turned a projection (2-material
water/lipid, overdetermined, self-checking) into an inversion (3-material, exactly determined,
credulous). That is the structural cost of the third material.

How bad the inversion is depends on the shape of the triangle, measured by the conditioning of
$G$. At the canonical pair,

$$
G = \begin{pmatrix} -111.7 & 270.6 \\ -81.2 & 290.1 \end{pmatrix} ,
\qquad
\operatorname{cond}(G) = 16.9 .
\qquad\qquad (7)
$$

The three tissues are all low-$Z$ and near-water, so their vertices are nearly collinear — the
triangle is a **sliver**, and water and protein in particular sit close together in the plane. A
sliver means $G$ maps a round noise ball in HU-space into a long thin ellipse in
$(f_l, f_p)$-space: the fraction most aligned with the sliver's short axis, **$f_p$**, is the
high-variance one. This is the Alvarez–Macovski ceiling — CT attenuation is intrinsically 2-D
(photoelectric + Compton), so three low-$Z$ materials cannot be cleanly separated by two energies
no matter how clean the data. The information that stabilises $f_p$ has to come from **spatial
pooling** ($\sqrt N$ over an ROI core) or from a **prior** — not from more energies at this scale.
This notebook takes the pooling route only; no prior is implemented (§8).

§7 returns to $\operatorname{cond}(G)$: the 70/150 pair is 3.5× worse-conditioned than 40/70
(cond 4.8), yet the pooled ROI accuracy is unaffected, which is the counterintuitive finding the
`WLP_PAIR` experiment was built to show.

---

## 4. Drawing the compositions

Three composition sets are drawn from **disjoint random streams**, so the surface is never fit and
tested on the same mixture. Two generators produce them, and which generator feeds which set is the
whole design of §6.

**Spanning (`diverse_comps`)** — uniform over the composition triangle: $f_l \in [0.05, 0.95]$,
$f_p \in [0, 0.30]$, $f_w = 1 - f_l - f_p$ floored at 0.02. This is the generator behind **both** the
52 calibration cores **and** the 129-ROI spanning test set. Fitting the surface over the whole
triangle is deliberate: a calibration must interpolate, never extrapolate, wherever the decode is
later asked to run. Realised ranges on the spanning test set: $f_w \in [0.020, 0.834]$,
$f_l \in [0.052, 0.909]$, $f_p \in [0.000, 0.298]$.

**Physiological (`draw_wlp`)** — a smoothed bootstrap over the Woodard-1986 adipose table (inlined
in the notebook as `ADIPOSE_CSV`), keeping rows with lipid ≥ 50 % in states {healthy, obese,
reduced, comparison, unspecified}.

**The table is completed before it is fitted.** Woodard Fig. 1 tabulates lipid plus *one* other
component per row, so no single row fixes $(w, l, p)$. Closure does, with ash $a$ dropped
(0.05–0.95 mass %, no basis material to carry it) and the remaining triple renormalised:

$$
\text{row gives } (l, w) \;\Rightarrow\; p = 100 - l - w - a ,
\qquad
\text{row gives } (l, p) \;\Rightarrow\; w = 100 - l - p - a .
$$

Checked against the four studies that report both: closure − direct $= +1.00, +0.55, -0.64,
-2.81$ mass % — unbiased, scatter ≈ 1.6 pp. Accounting: **59 rows → 56 kept → 48 groups → 43
completable studies**, 18 of which print protein directly and 25 of which are recovered by closure.

Fitting *studies* rather than *rows* is what the closure buys, and it moves the fit two ways.
**Selection** — the protein share $q = p/(100-l)$ is now fitted on all 43 studies instead of only
the 18 that print protein, which are systematically low ($q = 0.129 \pm 0.099$ direct vs
$0.206 \pm 0.166$ by closure), so the row-level fit was discarding 25 of 43 studies *and* biasing
the survivors. **Weighting** — rows repeating one component inside a study are averaged first and
the lipid KDE is built per study, so Woodard 1986 at lipid 70.0 counts once rather than three
times, and Forbes 1953/1956, Pawan & Clode 1960 and Baker 1969 once rather than two or three times.

For each draw, with $L$ the 40 distinct study lipid mass-percents:

$$
l = L[\text{rand}] + b_L\,\mathcal N(0,1)
\quad\textbf{redrawn until } 50 \le l \le 99 ,
\qquad b_L = \operatorname{std}(L)\,|L|^{-1/5} = 4.69\ (\text{Scott});
$$
$$
p = (100 - l)\,\operatorname{logistic}\!\big(\mu_z + \sigma_z\,\mathcal N(0,1)\big),
\quad z = \operatorname{logit}\frac{p}{100 - l},\ \ \mu_z = -1.85,\ \sigma_z = 0.98;
\qquad w = 100 - l - p ,
$$

then mass→volume by $f_v \propto (\text{mass}_v/\rho_v)$, normalised. The logit keeps $f_p > 0$; the
KDE reproduces the physiological $f_w\!\leftrightarrow\!f_l$ anticorrelation from closure.

**Rejection, not clamping.** The lipid latent is redrawn until it lands in $[50, 99]$, which gives
the KDE *truncated and renormalised* to that interval. Clamping is not truncation: it maps the
out-of-range tail onto the two endpoints instead of removing it, piling 1.6 % of the mass onto
$l = 50$ and $l = 99$ — visible downstream as a spike at $f_l \approx 0.52$. The generator-check
figure verifies the sampled histogram against this truncated-renormalised law by quadrature over
the two latents $(l, z)$, so a departure there is a sampling bug rather than a smoothing artifact.

![`draw_wlp` generator check: 4000 draws against the 43 closure-completed studies (left, in the
composition triangle) and each marginal against the exact generative density, obtained by quadrature
over the generator's two latents on a 900×900 grid rather than fitted to the sample (right). The
lipid marginal carries no atoms at 0.52 or 0.92, which is what changed when the clamp became a
rejection.](assets/fig_kde_generator_check.png)

Over 20 000 draws the envelope is

| fraction | mean | sd | 2.5 % | 97.5 % |
|---|---|---|---|---|
| $f_w$ | 0.2046 | 0.0895 | 0.0537 | 0.3968 |
| $f_l$ | 0.7633 | 0.0967 | 0.5650 | 0.9322 |
| $f_p$ | 0.0321 | 0.0304 | 0.0026 | 0.1166 |

— a band far narrower than the triangle the spanning set covers. Only **26 of the 129** spanning
test ROIs fall inside this marginal 95 % box, which is why the physiological accuracy is **measured
on its own set** rather than read off a subset of the spanning one: a subset that small would carry
no statistics. The count is an upper bound in any case, since the box is the *marginal* per-fraction
95 % region, a superset of the joint one.

![The **raw** table behind the generator: Woodard & White 1986 Fig. 1 as inlined in `ADIPOSE_CSV` —
59 rows drawn from 10 sources, water / protein / ash mass-percent against lipid mass-percent, filled
circles tabulated and crosses digitized from the figure. The dashed line is the lipid ≥ 50 % cut.
`draw_wlp` does not fit these rows; it fits the 43 studies the closure above completes out of them.
The visible water-versus-lipid anticorrelation is that closure, and it is what the KDE
reproduces.](assets/fig1_adipose_composition.png)

**The physiological test set mirrors the spanning test set exactly** — same phantom, same insert
geometries, same 5 × 13 circular plus 4 × 16 sector split, same ROI count. The *only* difference
between the two is where the compositions come from. That is what makes §6 a controlled comparison:
any gap between the two tables is attributable to the composition distribution and to nothing else.

**What a wide spread does to CCC.** For a recovered value $\hat f = f + e$ with zero-mean error of
variance $\sigma_e^2$, over a set of true values of variance $s_f^2$, Lin's coefficient (20) reduces
to

$$
\text{CCC} \;=\; \frac{2\,s_f^2}{2\,s_f^2 + \sigma_e^2}
\;=\; \frac{1}{1 + \tfrac12\,(\sigma_e/s_f)^2} .
$$

CCC is therefore a function of the **error-to-spread ratio**, not of the error. Widening the true
spread at fixed accuracy drives CCC toward 1. The uniform draw gives the spanning set the widest
spread any WLP test could have, so **its CCC is an upper bound**, not a neutral score — the
physiological set reports a lower CCC at comparable accuracy purely because $s_f$ is smaller. RMSE
is in fraction units and does not move with the range, so **RMSE leads every table in §6**, and
every CCC is quoted beside the true-value standard deviation $s_f$ that produced it. (This corrects
an earlier revision of this section, which asserted the opposite — that the wide uniform draw kept
the coefficients from being "inflated by a narrow spread". The identity above says the wide draw is
exactly what inflates them.)

| set | generator | comp seeds | sim seeds | sims × inserts | ROIs |
|---|---|---|---|---|---|
| calibration | `diverse_comps` | 1001–1004 | 11–14 | 4 × 13 circular | **52** |
| spanning test — circular | `diverse_comps` | 91260709–91260713 | 201–205 | 5 × 13 | 65 |
| spanning test — sector | `diverse_comps` | 70260709–70260712 | 401,402,405,406 | 4 × 16 | 64 |
| **spanning test total** | | | | | **129** |
| physiological test — circular | `draw_wlp` | 81260709–81260713 | 301–305 | 5 × 13 | 65 |
| physiological test — sector | `draw_wlp` | 60260709–60260712 | 601,602,605,606 | 4 × 16 | 64 |
| **physiological test total** | | | | | **129** |

Realised ranges on the physiological test set: $f_w \in [0.034, 0.425]$, $f_l \in [0.533, 0.965]$,
$f_p \in [0.001, 0.132]$.

---

## 5. The inverse

### 5.1 The calibration surface — a direct decode

The exact inverse would be $\theta = G^{-1}(m - p_w)$ using the theoretical endpoints. The notebook
does **not** do that. Instead it fits an empirical map from measured HU straight to each fraction,
which absorbs the residual beam-hardening / basis offset of (5) without a separate debiasing step.
Define the quadratic feature vector

$$
\phi(\mathrm{HU}_{70},\mathrm{HU}_{150}) =
\big[\,1,\ \mathrm{HU}_{70},\ \mathrm{HU}_{150},\ \mathrm{HU}_{70}^2,\ \mathrm{HU}_{150}^2,\ \mathrm{HU}_{70}\mathrm{HU}_{150}\,\big] ,
\qquad\qquad (8)
$$

and fit three coefficient vectors $c_w, c_l, c_p$ by ordinary least squares against the known
fractions of the 52 calibration cores:

$$
c_i = \arg\min_c \sum_{k=1}^{52}\big(c^{\mathsf T}\phi(m_k) - f_{i,k}\big)^2 ,
\qquad i \in \{w, l, p\} .
\qquad\qquad (9)
$$

The three surfaces are fit **independently**, so a raw evaluation need not sum to one; the decode
closes it by normalising:

$$
(\tilde f_w, \tilde f_l, \tilde f_p) = \big(c_w^{\mathsf T}\phi,\ c_l^{\mathsf T}\phi,\ c_p^{\mathsf T}\phi\big),
\qquad
\hat f_i = \frac{\tilde f_i}{\tilde f_w + \tilde f_l + \tilde f_p} .
\qquad\qquad (10)
$$

Fitted coefficients (canonical pair; $\mathrm{HU}$ in units of HU):

$$
c_w = [\,0.9817,\ 0.03056,\ -0.03209,\ 1.0\!\times\!10^{-5},\ 3.0\!\times\!10^{-5},\ -4.0\!\times\!10^{-5}\,]
$$
$$
c_l = [\,0.00791,\ -0.02424,\ 0.02265,\ -1.0\!\times\!10^{-5},\ -3.0\!\times\!10^{-5},\ 3.0\!\times\!10^{-5}\,]
$$
$$
c_p = [\,0.01040,\ -0.00632,\ 0.00944,\ -0.0,\ -1.0\!\times\!10^{-5},\ 1.0\!\times\!10^{-5}\,]
$$

The quadratic terms are $O(10^{-5})$ — the surface is nearly the linear inverse $G^{-1}$, with the
curvature mopping up second-order recon nonlinearity. Fit quality on the calibration set:
$R^2(f_w)=0.996$, $R^2(f_l)=0.997$, $R^2(f_p)=0.998$.

**Worked decode** (a circular test insert, held out from the fit). Measured ROI-mean HU
$(\mathrm{HU}_{70},\mathrm{HU}_{150}) = (-21.29,\ 0.47)$, true composition
$(f_w, f_l, f_p) = (0.301,\ 0.547,\ 0.152)$. Evaluate the three surfaces:

$$
\tilde f_w = c_w^{\mathsf T}\phi = 0.3196,\qquad
\tilde f_l = c_l^{\mathsf T}\phi = 0.5320,\qquad
\tilde f_p = c_p^{\mathsf T}\phi = 0.1484 ,
$$
$$
\tilde f_w + \tilde f_l + \tilde f_p = 1.00000
\quad\Longrightarrow\quad
(\hat f_w, \hat f_l, \hat f_p) = (0.320,\ 0.532,\ 0.148) .
$$

The raw surfaces already sum to 1.00000 here, so normalisation is a null correction — the three
independent fits are jointly consistent on real test data. The decode lands within 0.019 of truth
on every fraction. (Cross-check: this true composition sits at theoretical HU
$f_l p_l + f_p p_p = (-20.05,\ -0.41)$, within the recon residual (5) of the measured
$(-21.29, 0.47)$ — the loop closes.)

### 5.2 The noise model

Each energy carries a heteroscedastic noise level. The notebook fits a convex quadratic in HU by
least squares over the calibration cores' within-ROI σ, dropping to affine if the curvature comes
out negative:

$$
\sigma_E(\mathrm{HU}) = a_E\,\mathrm{HU}^2 + b_E\,\mathrm{HU} + c_E ,\qquad a_E \ge 0 .
\qquad\qquad (11)
$$

Over the soft-tissue HU range actually sampled (roughly −85 to +60 HU) the fit is essentially flat:

$$
\sigma_{70}(\mathrm{HU}) \approx 9.7\ \mathrm{HU}\ \ (a=0,\ b=0.0022,\ c=9.73),
\qquad
\sigma_{150}(\mathrm{HU}) \approx 2.2\ \mathrm{HU}\ \ (a=3.5\!\times\!10^{-5},\ b\approx0,\ c=2.23) .
$$

These are the quadratic-fit intercepts used for the per-voxel σ_f weighting in the map step; see (16), §5.4.
The out-of-triangle **noise ellipse** in §5.3 instead uses the pooled within-ROI residual covariance
directly — its standard deviations are $\sigma_{70}=9.7$ and $\sigma_{150}=2.3$ HU, matching the
intercepts above to within rounding (pooled $\sigma_{150}=2.27$ vs fitted $2.23$).

The 70 keV channel is ~4× noisier than 150 keV — the photoelectric-rich low-energy VMI amplifies
both contrast and noise. The two channels are synthesized from the *same* basis maps, so their
noise co-fluctuates; the inter-energy correlation from the pooled centred within-ROI residuals
(19 872 voxels) is

$$
\rho = \frac{\sum_i \delta_{70,i}\,\delta_{150,i}}
            {\sqrt{\sum_i \delta_{70,i}^2}\,\sqrt{\sum_i \delta_{150,i}^2}} = 0.787 .
\qquad\qquad (12)
$$

This defines the per-voxel noise covariance

$$
\Sigma = \begin{pmatrix} \sigma_{70}^2 & \rho\,\sigma_{70}\sigma_{150} \\
\rho\,\sigma_{70}\sigma_{150} & \sigma_{150}^2 \end{pmatrix} ,
\qquad\qquad (13)
$$

which the map step propagates through (16), §5.4, into a per-voxel fraction uncertainty, and which also defines
the metric for the out-of-triangle handling next.

![Left: per-rod σ(HU) at each VMI energy with the fitted convex quadratic — σ₇₀ ≈ 9.7 HU ≈ 4× σ₁₅₀ ≈
2.2 HU, flat over the soft-tissue range. Right: joint residual scatter of the two channels, ρ = 0.79,
so Σ is a tilted ellipse.](assets/fig2_noise.png)

### 5.3 Points outside the triangle — the noise-ellipse MLE

Equation (3) says a noiseless mixture lands *inside* the triangle $\{f_w, f_l, f_p \ge 0\}$. A noisy
measurement need not: the decode (10) divides three independently-fit surfaces by their sum, so
a voxel scattered off the manifold by the $\pm\sigma$ measurement scatter can produce a **negative** fraction — a
composition that does not physically exist. This is not rare. On the 129 spanning test ROIs, **27.8 % of
individual voxels decode to an infeasible composition** ($f_w < 0$ in 16 %, $f_p < 0$ in 7 %,
$f_l < 0$ in 5 %; the most negative reaches $f_w = -0.94$). The decode as written simply passes
these through — the reported fraction is then a linear extrapolation past a vertex, not a
composition.

The principled fix is the same maximum-likelihood step the 2-material water/lipid decode uses, now
in two dimensions. Under Gaussian noise with covariance $\Sigma$ of (13), the log-likelihood of a
composition $\theta = (f_l, f_p)$ given a measurement $m = (\mathrm{HU}_{70}, \mathrm{HU}_{150})$ is

$$
\log \mathcal L(\theta \mid m) = -\tfrac12\,(m - b - G\theta)^{\mathsf T}\,\Sigma^{-1}\,(m - b - G\theta) + \text{const},
\qquad\qquad (14)
$$

where $G = [\,p_l - p_w \mid p_p - p_w\,]$ is the endpoint matrix of (6) and $b$ is the calibration
bias of (5) (the mean recon−theory offset, $b = (-2.26,\ +0.51)$ HU). **The maximum-likelihood
feasible composition is the point on the triangle that minimises the $\Sigma^{-1}$-weighted
(Mahalanobis) distance to the measurement** — not the Euclidean-closest point. This distinction is
the whole content of "noise ellipse": because $\sigma_{70} \approx 4\,\sigma_{150}$ and
$\rho = 0.79$, the equal-likelihood contours are **tilted ellipses**, not circles, so the closest
feasible composition in likelihood is generally *not* the one you would get by clamping the raw
decode. Concretely, the projection maps the measurement to

$$
\hat\theta = \arg\min_{\theta \in \triangle}\ (\theta - \theta^\star)^{\mathsf T}\,A\,(\theta - \theta^\star),
\qquad A = G^{\mathsf T}\Sigma^{-1}G,
\qquad \theta^\star = G^{-1}(m - b),
\qquad\qquad (15)
$$

evaluated in closed form by projecting $\theta^\star$ onto each of the three triangle edges in the
metric $A$ and keeping the nearest — an $O(1)$ operation per point, no iteration
(`proj_simplex` / `decode_feas` in the notebook). The metric $A$ is exactly the Fisher information
of $\theta$, so this is the constrained MLE, and it reduces to the ordinary decode whenever the raw
result is already interior.

**Where to apply it — and where not.** The natural temptation is to project every voxel. That is
*wrong*, and quantifiably so: projecting each noisy voxel before averaging a ROI rectifies the
noise (a one-sided clamp is a nonlinear operation, so $\mathbb E[\text{clamp}(x)] \ne
\text{clamp}(\mathbb E[x])$ — Jensen), which drags the pooled fraction toward the interior and
*inflates* error. On the spanning set per-voxel projection drops the pooled $f_w$ concordance from
$0.996$ to $0.980$. The infeasible voxels are not a modelling failure to be corrected point by
point — they are the expected noise excursions of genuine near-edge compositions: **96 % of them
sit within $2\sigma$ of the triangle** (median Mahalanobis distance $0.70\sigma$). Averaging the
ROI in the *measurement* domain lets those excursions cancel, which is what the $\sqrt N$ pooling of
§6 already does.

So the estimator keeps the two domains separate:

- **per-voxel point accuracy and the map** use the raw `decode` — noise is meant to average out
  spatially (§5.4), and projecting first would bias it;
- **the pooled ROI composition** is read through `decode_feas`, which is feasible by construction:
  it applies the noise-ellipse projection only to the pooled mean, and only when that mean still
  lands outside. Only **7 of the 129 spanning ROI means** are outside the triangle at all, and projecting
  them leaves the concordance unchanged (pooled-feasible CCC $f_w/f_l/f_p = 0.996/0.997/0.998$)
  while guaranteeing every delivered composition is physical.


![The decomposition triangle and the noise-ellipse MLE. Left: the water/lipid/protein endpoints form
a near-collinear sliver (cond G = 16.9); 27.8 % of per-voxel decodes (purple) fall outside it under
noise. Right: zoom on the water–lipid corner — the noise covariance Σ is a tilted ellipse
(σ₇₀ = 9.7, σ₁₅₀ = 2.3 HU pooled residual std, ρ = 0.79), and the 7 of 129 spanning ROI means whose pooled decode still lands
outside are projected back onto the triangle along the Σ⁻¹ (Mahalanobis) metric.](assets/fig_decode_triangle_noise.png)

### 5.4 From decode to map — the σ_f-weighted Huber-TV

The per-voxel decode is unbiased but speckled — the sliver of §3 makes each voxel's $(f_l, f_p)$
noisy. When the deliverable is a *map* rather than an ROI mean, each voxel borrows strength from its
neighbours, but only where the map is locally flat.

**Step 1 — propagate σ into a per-voxel fraction precision.** The decode is a smooth function
$f(\mathrm{HU}_{70},\mathrm{HU}_{150})$, so first-order error propagation through the surface
gradients $\partial f_i/\partial\mathrm{HU}_E = c_i^{\mathsf T}\partial_E\phi$ gives each fraction's
variance under the covariance (13):

$$
\operatorname{Var}(f_i) =
\Big(\tfrac{\partial f_i}{\partial\mathrm{HU}_{70}}\Big)^2 \sigma_{70}^2
+ \Big(\tfrac{\partial f_i}{\partial\mathrm{HU}_{150}}\Big)^2 \sigma_{150}^2
+ 2\rho\,\tfrac{\partial f_i}{\partial\mathrm{HU}_{70}}\tfrac{\partial f_i}{\partial\mathrm{HU}_{150}}\sigma_{70}\sigma_{150} ,
\qquad\qquad (16)
$$

and the data weight is the inverse total fraction variance,
$w = 1/\max(\operatorname{Var}(f_l) + \operatorname{Var}(f_p),\ 10^{-6})$.

*Worked* (at the §5.1 ROI, $\mathrm{HU}=(-21.29, 0.47)$): $\sigma_{70}=9.68$, $\sigma_{150}=2.23$,
$\rho=0.787$; the $f_l$ surface gradients are $\partial_{70}=-0.0240$, $\partial_{150}=+0.0221$,
giving a **per-voxel** $\sigma_{f_l} = 0.196$ and $\sigma_{f_p} = 0.046$, hence $w = 24.7$. That
per-voxel $\sigma_{f_l}\approx0.20$ is exactly the speckle a single voxel carries; the observed
within-core scatter of the decode at this ROI is $0.211$ — the noise model predicts the realized
per-voxel spread to ~7 %.

**Step 2 — MAP map = data pull + edge-preserving prior.** Read the clean map as the minimiser of a
negative log-posterior with a Gaussian data term (weight $w$) and a coupled Huber-TV prior on
$(f_l, f_p)$:

$$
\hat f = \arg\min_{f}\ \sum_i w_i\,\lVert f_i - \hat f_i^{\text{decode}}\rVert^2
\ +\ \lambda \sum_{\langle i,n\rangle} \varphi_\varepsilon\!\big(\lVert f_i - f_n\rVert\big) .
\qquad\qquad (17)
$$

The Huber coupling between neighbours is $c_{in} = \lambda/\max(\lVert f_i - f_n\rVert,\ \varepsilon)$
— strong where the map is flat (noise averages out), weak across a genuine material edge (kept).
Lagging the diffusivity turns the minimisation into a weighted-Jacobi sweep, applied jointly to
$(f_l, f_p)$ and simplex-projected each pass:

$$
f_i \leftarrow \frac{w_i\,\hat f_i^{\text{decode}} + \sum_n c_{in} f_n}{w_i + \sum_n c_{in}} ,
\qquad
f_w = 1 - f_l - f_p .
\qquad\qquad (18)
$$

Parameters $\lambda = 12.12$ (golden-section on calibration only, `wlp_model_70_150.toml`),
$\varepsilon = 0.04$, 25 sweeps. The map is **boundary-agnostic** by
construction — it uses no ground-truth insert boundary, only HU-gated soft tissue
($-300 < \mathrm{HU}_{150} < 250$, cutting lung/gas below and bone/mineral above). This is the
honest map: real pericoronary fat gives you no ground-truth boundary, so a decomposition that
secretly used one would not transfer. Figures 3–4 contrast it against the ground-truth-pooled map,
which looks cleaner precisely because it cheats with a boundary you do not have.

**Why the per-pass projection is *Euclidean*, not the Mahalanobis metric of (15).** The map's
simplex projection is a plain non-negativity clamp, and it is deliberately kept separate from the
ROI-level MLE of §5.3. Two measured reasons. (i) On this phantom's fat ring the Mahalanobis metric
is the *wrong* projection: the ring is ICRU-44 adipose, whose true composition
($f_l = 0.81,\ f_w = 0.24,\ f_p = -0.05$) sits just below the water–lipid edge, i.e. barely outside
the triangle. The metric $A = G^{\mathsf T}\Sigma^{-1}G$ is $\sim\!1700\times$ anisotropic with its
cheap direction nearly along $f_l$, so projecting adipose onto the $f_p=0$ edge slides it *up the
lipid axis* to $f_l \approx 0.99$ (looks pure lipid), whereas the Euclidean clamp leaves it at the
correct $0.81$. (ii) On the scored heart rods the two clamps are indistinguishable (median
$|\Delta f_l| = 0.0006$; spanning-set ROI $f_l$ CCC $0.975$ Euclidean vs $0.977$ Mahalanobis). So the
noise-ellipse metric earns its place only at the pooled ROI decode (§5.3), where the quantity is a
single mean; on a *per-voxel* map any one-sided clamp already trades ROI accuracy for a feasible
picture (unclamped ROI $f_l$ CCC $0.992$ → clamped $0.975$, the Jensen effect of §5.3 acting
pixelwise), and the gentler Euclidean clamp is the safer default.

![The delivered map (λ = 12.12, simplex once), boundary-agnostic: only lung and bone are HU-gated
out. Left to right: the 150 keV VMI, then $f_w$, $f_l$, $f_p$ on a fixed 0–1 scale. The check is the
fat ring — it reads ≈ 0.8 lipid, bright but not saturated, which is ICRU-44 adipose (§2.3) rather
than pure triglyceride.](assets/fig3_delivered_map.png)

![Left: true rod fractions. Middle: the delivered boundary-free map, which keeps within-rod texture
and partial-volume edges. Right: the same data pooled inside the ground-truth rod boundary — cleaner
only because it was handed a boundary real fat never provides.](assets/fig4_honest_vs_pooled.png)

### 5.5 Integrated-HU — total lipid without a boundary

Partial volume smears a small fat object past its visible edge, so lipid counted only inside the
object's extent is under-reported. A normalised FBP point-spread function conserves the integral, so
integrating over object + skirt recovers what the edge lost — provided a background is subtracted,
since muscle does not decode to zero lipid.

The estimator is four lines of arithmetic on one slice, run on four separate scans with one centred
insert of $f_l = 0.85$ and radius $r \in \{4, 6, 9, 12\}$ mm.

1. Decode every pixel with the **affine** lipid map
   $\hat f_l^{\text{aff}} = 0.00962 - 0.02392\,\mathrm{HU}_{70} + 0.02194\,\mathrm{HU}_{150}$
   (`wlp_decomposition.jl:453`). Affine, not the poly2 surface (10), because only a linear decode
   commutes with the PSF — that commutation is the entire conservation argument.
2. Fit a background $b(i,j)$: a 6-term quadratic in pixel offsets from the insert centroid,
   least-squares over the ~17 000 muscle-labelled pixels within 60 mm (`:812`). Quadratic, so it
   absorbs FBP cupping. At the centre $b_0 \approx -0.148$ — muscle affine-decodes to about $-15\,\%$
   lipid, which is why subtracting it is not optional.
3. Integrate excess lipid over a disk of radius $r_{\text{px}} + m$, sweeping the margin
   $m = 0 \dots 16$ recon-px (`:816–823`; $1$ px $= 0.742$ mm, so the shipped $m = 8$ px is 5.94 mm):

$$
\widehat{L}(m) = \sum_{\|x - x_0\| \le r_{\text{px}} + m}
\big(\hat f_l^{\text{aff}}(x) - b(x)\big)\;\Delta A .
\qquad\qquad (19)
$$

4. Divide by the truth for a disk of radius $r$, $L_{\text{true}} = \pi r^2 (f_l^{\text{aff}} - b_0)$
   with $f_l^{\text{aff}} = 0.761$ the affine decode of the *theoretical* mixture HU (`:808`).

Both curves in fig 6 are $\widehat{L}(m)/L_{\text{true}}$ from this one expression. "Naive
object-extent" is $m = 0$ and "integrated" is $m = 8$; they are the same line of code at two
margins, not two methods, and the left panel is the right panel read off at those two $m$ values.

| object radius | $L_{\text{true}}$ (mm²) | $m=0$ (naive) | $m=8$ (integrated) |
|---|---|---|---|
| 4 mm | 46 | 43 (94 %) | 54 (118 %) |
| 6 mm | 103 | 108 (105 %) | 121 (118 %) |
| 9 mm | 231 | 247 (107 %) | 272 (117 %) |
| 12 mm | 410 | 435 (106 %) | 455 (111 %) |

The shape is the result: the $m=0$ curve falls below unity as the object shrinks toward the PSF
width, the $m=8$ curve does not. At $r = 12$ mm the gain from $m=0$ to $m=8$ is $+4.8$ pp, which is
the geometric partial-volume loss almost exactly — perimeter $2\pi r_{\text{px}}$ times $\approx 0.7$ px
of PSF spread, half of it outside, over area $\pi r_{\text{px}}^2$, is 4.4 %. The skirt is recovering
real lipid, not over-counting it.

The over-unity *level* is a denominator artefact and should not be read as method bias. $L_{\text{true}}$
uses $f_l^{\text{aff}} = 0.761$, the affine decode evaluated at theoretical HU, while $\widehat{L}$
applies the same decode to recon HU, where the insert cores measure 0.86–0.89. A recon-minus-theory
offset of $(-2, +2.6)$ HU at 70/150 keV, through the decode coefficients $(-0.0239, +0.0219)$, is
$+0.10$ in $f_l$ — against $(f_l^{\text{aff}} - b_0) = 0.906$ that is $+11\,\%$. Referencing the
truth to $f_l = 0.85$ instead divides every plotted ratio by 1.098 and gives $m=0$ at
0.855 / 0.960 / 0.971 / 0.966 and $m=8$ at 1.070 / 1.076 / 1.069 / 1.010. The $-10.5\,\%$
composition bias of the affine decode ($0.761$ vs the true $0.85$) is the same fact seen from the
other side, and it is common to both curves.

The $r = 4$ mm curve's wiggle is noise, not a trend. Per-pixel standard deviation of
$\hat f_l^{\text{aff}} - b$ over muscle is 0.325, so the standard error of the sum over the annulus
between $m = 8$ and $m = 16$ is 5.3 mm², which is 11.6 % of $L_{\text{true}}$ at $r = 4$ mm but
1.6 % at $r = 12$ mm. That is the whole difference between the swinging blue curve and the flat
pink one.

![Excess lipid recovered as a fraction of truth. Left: against object radius, at margin 0 (naive
object extent, red) and margin 8 recon-px (integrated, green). Right: against integration margin,
one line per radius, dotted line at the shipped margin 8. Both panels come from the same four scans
and the same estimator. The over-unity level is a denominator effect (truth referenced to the
affine decode's 0.761 rather than the true 0.85); the result is the *shape* — flat for the
integrated measure, falling for the naive one as the object approaches the PSF
width.](assets/fig6_integrated_hu.png)

---

## 6. Validation against truth

Two held-out test sets, each 129 ROIs on identical geometry, each disjoint from the 52 calibration
cores and from each other (§4):

- the **physiological set**, compositions drawn from the Woodard adipose KDE — the
  deployment-relevant number, because pericoronary fat lives in that band;
- the **spanning set**, compositions uniform over the whole triangle — a stress test, which asks
  whether the surface still holds where no fat ever goes.

**RMSE leads.** It is in fraction units and does not move when the true-value range moves, so it is
the only metric comparable across the two sets. CCC follows, quoted beside the true-value standard
deviation $s_f$ that produced it, because $\text{CCC} = 1/(1 + \tfrac12(\sigma_e/s_f)^2)$ (§4) rises
with spread: the spanning CCC is an upper bound on what any narrower distribution can score at the
same accuracy. This is the result the rest of the document exists to support:

![Recovered versus true volume fractions for the delivered estimator, both held-out sets: **top row
physiological** (`draw_wlp`, the deployment headline), **bottom row spanning** (`diverse_comps`, the
stress test), 129 ROIs each (65 circular, blue; 64 sector, orange) on identical geometry through an
identical estimator — only the composition distribution differs, plus an independent noise draw.
Each panel is annotated RMSE-first, with the true-value spread $s_f$ printed beside its CCC:
**compare RMSE between the rows, never CCC**, since CCC rises with $s_f$ by the identity above.
Error bars are the standard error of the ROI mean from the raw decode with n_eff = N/2.1 for the
ρ = 0.79 inter-energy correlation — not the standard deviation of the TV'd map, which TV shrinks
without making the mean any more certain. The sector set, whose boundary geometry never entered the
calibration, lies on the same line as the circular set in both
rows.](assets/fig5_scatter.png)

Point accuracy is the per-voxel decode averaged over each eroded core; agreement is Lin's
concordance correlation coefficient (CCC), which penalises both scatter and any departure from the
identity line (unlike Pearson $r$):

$$
\text{CCC} = \frac{2\,s_{tp}}{s_t^2 + s_p^2 + (\bar t - \bar p)^2} .
\qquad\qquad (20)
$$

**Physiological set — the deployment-relevant result** (129 ROIs, raw per-voxel decode pooled per
eroded core):

| fraction | RMSE | CCC | true-value sd $s_f$ | slope | $R^2$ | true range |
|---|---|---|---|---|---|---|
| $f_w$ | **0.0253** | 0.964 | 0.090 | 1.040 | 0.921 | $[0.034, 0.425]$ |
| $f_l$ | **0.0212** | 0.978 | 0.099 | 1.031 | 0.954 | $[0.533, 0.965]$ |
| $f_p$ | **0.0052** | 0.984 | 0.029 | 0.986 | 0.968 | $[0.001, 0.132]$ |

**Spanning set — the stress test** (129 ROIs, same estimator, same geometry, uniform compositions):

| fraction | RMSE | CCC | true-value sd $s_f$ | slope | $R^2$ | true range |
|---|---|---|---|---|---|---|
| $f_w$ | **0.0233** | 0.996 | 0.246 | 1.009 | 0.991 | $[0.020, 0.833]$ |
| $f_l$ | **0.0189** | 0.997 | 0.241 | 1.014 | 0.994 | $[0.052, 0.909]$ |
| $f_p$ | **0.0050** | 0.998 | 0.089 | 0.995 | 0.997 | $[0.000, 0.298]$ |

The physiological RMSE **exceeds** the spanning RMSE on all three fractions — by 9 % ($f_w$), 12 %
($f_l$) and 4 % ($f_p$). Under this raw decode the whole-triangle stress test is therefore *not* the
conservative case: the surface is measurably less accurate inside the adipose band than averaged
over the triangle, and the physiological column is the one that governs deployment. The gap is small
in absolute terms — no fraction differs by more than 0.0023 between the sets — but it runs the wrong
way, so it is stated rather than assumed away. All six CCCs clear the pre-registered
$\text{CCC} > 0.9$ target, and slopes sit within 1.4 % of unity on the spanning set and 4.0 % on the
physiological one, so there is no systematic gain error in either regime. $f_p$ has the smallest
RMSE on both sets only because its true range is narrow; relative to its range it is the hardest
fraction, exactly as the sliver of §3 predicts — and the physiological set makes that concrete,
since an RMSE of 0.0052 against an $s_f$ of 0.029 is 18 % of the entire between-ROI spread. The CCC
columns are **not** comparable across the two tables: the spanning set's wider $s_f$ inflates it by
construction (§4); that is what the RMSE columns are for. Quantitatively — evaluating the §4
identity at the *physiological* spread with the *spanning* set's own delivered RMSE gives
$\text{CCC} = 2(0.099)^2 / (2(0.099)^2 + (0.0236)^2) = 0.972$, which is exactly where the measured
physiological delivered CCC sits. The whole gap from 0.995 to 0.972 is spread, not accuracy.

**How $f_w$ is computed — previously an open defect, now closed.** $f_w$ is closure,
$f_w = 1 - f_l - f_p$, and it is never one-sided-clamped. A per-voxel $\max(1 - f_l - f_p,\ 0)$
applied *ahead* of the ROI mean is exactly the Jensen bias §5.3 refuses: on the raw decode
($\lambda = 0$), where 16.3 % of spanning core voxels (5661 / 34 696) decode to $f_w < 0$, it lifts
the low-$f_w$ end and drags the raw $f_w$ slope from 1.009 to 0.903. $f_l$ and $f_p$ are untouched
by it, which is why only $f_w$ ever moved. An earlier revision of this section tabulated the
unclamped rows while the notebook's `score_rois` still clamped, and flagged the gap as a defect in
the scorer; the clamp has since been removed, and the closure is now written **once** as
`fw_closure` and shared by its three consumers — the delivered map (`deliver`), the scorer
(`score_rois`) and the shipped product (`wlp_apply`) — so the tables, fig 5 and the product can no
longer disagree about $f_w$.

On the *delivered* path the clamp was never doing physics. After the `:once` simplex projection
$f_l, f_p \ge 0$ and $f_l + f_p \le 1$ hold by construction, so $1 - f_l - f_p \ge 0$ in exact
arithmetic. In floating point the renormalisation $(a, b) \mapsto (a/s,\ b/s)$ at $s > 1$ can leave
$a/s + b/s$ above 1 by one unit in the last place — over $2\times10^6$ random $(a,b)$ with
$a + b > 1$ this happens on 11.15 % of them, with a most-negative residual of
$-2.220446 \times 10^{-16}$, i.e. exactly $\varepsilon_{\text{mach}}$. On the delivered map itself
it reaches 2735 of the 87 243 gated voxels (3.1 %), most negative
$-1.7 \times 10^{-16}$: round-off, not a negative fraction. That one-ulp difference is the whole
content of the clamp on the delivered map, and it is what made `deliver` and `wlp_apply` disagree
until the shared definition landed. The *"`wlp_apply` must reproduce the delivered map"* invariant
in the notebook is what caught it — an exact `isequal` check on a quantity two code paths compute
separately is worth more than its cost precisely because it fires on differences this small.

Both tables score the **raw per-voxel decode pooled over each eroded core**. The *delivered*
estimator — the same decode after the σ_f-weighted Huber-TV and simplex projection of (17)–(18) —
costs ROI accuracy on the spanning set (RMSE 0.0275 / 0.0236 / 0.0068, CCC 0.994 / 0.995 / 0.997 at
$s_f$ = 0.246 / 0.241 / 0.089) and on the physiological set (RMSE 0.0249 / 0.0239 / 0.0053, CCC
0.964 / 0.972 / 0.983 at $s_f$ = 0.090 / 0.099 / 0.029). Against the raw decode on the *same* ROIs
it is 2 % better on $f_w$ but 13 % and 2 % **worse** on $f_l$ and $f_p$ on the physiological set,
and worse on all three (+18 %, +25 %, +36 %) on the spanning set. The §5.3 Jensen effect is paid on
both: any one-sided projection buys a feasible picture with a little ROI accuracy.

Comparing the two sets *through the delivered estimator*, the physiological RMSE is 10 % below the
spanning one on $f_w$ and 22 % below on $f_p$, but 1 % **above** it on $f_l$. That near-tie on $f_l$
is worth stating plainly, because an earlier revision of this section — written against the previous
composition generator — claimed a 2 % physiological advantage there and read it as evidence that TV
smooths better inside the adipose band. It does not: on $f_l$ the two sets are the same to within
1 %, and the genuine cross-set gain is on $f_p$, whose physiological range is narrow enough that TV
has almost no composition edge to cross. Both estimators are reported because they answer different
questions — the tables are how
faithful the surface is, the figure is what ships.

On the spanning set, pool-then-decode matches the raw per-voxel decode on $f_l$ to every digit
printed — CCC 0.997 and RMSE 0.0189 either way — confirming the pooling in §5.4 is not what carries
the accuracy here: the surface itself is faithful, and pooling is insurance for the map, essential
only for $f_p$. (The comparison is against the *raw* decode, not the delivered one; the delivered
$f_l$ sits at CCC 0.995 / RMSE 0.0236, and that difference is the TV cost quantified above, not a
pooling effect.)

A scatter plot hides *where* the error sits. Mapping it shows that it is almost entirely at
boundaries: the interiors are near-white in both phantoms, and the error lights up along every rod
and wedge edge, which is the partial-volume effect of §5.5 seen in two dimensions. This is the
result that matters for pericoronary fat, where the measurand is a thin layer and the boundary
fraction of the ROI is large.

![Circular phantom: true, recovered, and error for $f_w$ / $f_l$ / $f_p$. Fractions on a fixed jet
0–1 scale, error on a symmetric blue–white–red scale. Interior error is small and unstructured;
the rims carry it.](assets/fig8_gt_rec_error_circular.png)

![Sector phantom, same layout. The wedge boundaries — which the calibration never saw — are where
the error concentrates, while each wedge interior stays near zero. $f_p$ error is uniformly small
because its range is narrow, not because it is easy (§3).](assets/fig9_gt_rec_error_sector.png)

### 6.1 Can it see 5 HU? — the detectability calculation

Healthy and diseased pericoronary fat differ by only about **5 HU** in attenuation — the perivascular
fat attenuation index (FAI) of Antonopoulos *et al.*, *Sci Transl Med* **9**, eaal2658 (2017). That
is the whole clinical margin. Does it survive this method's own error?

Inflammation suppresses adipocyte lipid accumulation, so inflamed fat holds less lipid and more
aqueous phase — a displacement in the composition triangle, which is the coordinate this
decomposition measures directly.

**Known.**

| symbol | value | source |
|---|---|---|
| $\Delta\mathrm{HU}$ | 5 HU | FAI healthy-vs-diseased effect, Antonopoulos 2017 |
| $p_w(70),\ p_l(70),\ p_p(70)$ | $0,\ -111.69,\ +270.58$ HU | endpoints, §7 |
| $\operatorname{RMSE}(f_l)$ | 0.023923 | delivered estimator, **physiological set**, §6 |
| $\operatorname{RMSE}(f_p)$ | 0.005285 | delivered estimator, **physiological set**, §6 |
| $\sigma_{f_l},\ \sigma_{f_p}$ | 0.196, 0.046 | per-voxel, §5.4 worked example |
| $n_{\text{eff}}$ | $N/2.1$ | correlated-noise effective count, §6 |

**Want to know.** The smallest attenuation shift this method can resolve at the region level, in HU,
and how it compares with 5 HU.

**Anchor.** The steps below are anchored on the **physiological** set, because that is the
composition band pericoronary fat actually occupies; the spanning set's whole-triangle counterpart
is carried alongside in Step 6b. Both are the *delivered* estimator, the one `wlp_apply` ships.

**Assumptions.** (i) The composition shift is small enough that the decode is locally affine — it is,
by (3). (ii) The ROI is large enough that its mean is the reported quantity. (iii) The phantom RMSE
transfers to pericoronary fat — no phantom can establish this, and §8 lists the reasons it will
degrade. Note what is *not* assumed: $f_p$ is
free. Fixing it is the two-material model (Step 3b).

---

**Step 1 — the effect is a vector, not a scalar.** With $f_w = 1 - f_l - f_p$ eliminated, the
mixture rule (3) gives the HU at either energy as a linear form in the two free fractions:

$$
\Delta\mathrm{HU}_E \;=\; \Delta f_l\,\bigl(p_l - p_w\bigr)_E \;+\; \Delta f_p\,\bigl(p_p - p_w\bigr)_E ,
\qquad\qquad (21)
$$

and at 70 keV, with $p_w = 0$, $p_l = -111.7$, $p_p = +270.6$ HU (§7),

$$
\Delta\mathrm{HU}_{70} \;=\; -111.7\,\Delta f_l \;+\; 270.6\,\Delta f_p .
\qquad\qquad (22)
$$

**Protein is the stiffer lever by 270.6/111.7 = 2.4×**: one volume-percent of protein moves HU 2.4×
as far as one volume-percent of lipid.

**Step 1a — the 5 HU is a 120 kVp number; the levers are 70 keV.** The FAI is read off a
single-energy 120 kVp CCTA, so the effect and the levers live on different scales and the conversion
is only legitimate if they can be brought together. They can: after beam-hardening correction and
water calibration, a 120 kVp beam behaves as monoenergetic at $E_{\text{eff}} = 70.0$ keV
(`oxford_wlp_single_energy_math.md` §13), which is why the 70 keV lever is the right one to use. The
residual disagreement at fixed $E_{\text{eff}}$ is $|{-111.69} - ({-108.86})| = 2.8$ HU, i.e.
**2.5 %** on the lipid lever — negligible next to the margins below.

The caveat is $E_{\text{eff}}$ itself, not the lever: a $\pm 5$ keV error in $E_{\text{eff}}$ moves
$f_w$ by $\pm 0.023$ to $\pm 0.04$, which is the size of the entire effect. That error is
**common-mode** — the same scanner and protocol image both the healthy and the diseased fat — so it
largely cancels in a *difference* and this calculation survives. It does not cancel in an *absolute*
composition, so $E_{\text{eff}}$ must be pinned per scanner before any absolute $f_l$ is quoted.

**Step 1b — the two pure routes to 5 HU.** Setting each term alone to $+5$ HU:

$$
\Delta f_l \;=\; \frac{5}{-111.7} \;=\; -0.0448 ,
\qquad
\Delta f_p \;=\; \frac{5}{270.6} \;=\; +0.0185 .
\qquad\qquad (23)
$$

Losing 4.5 volume-percent lipid and gaining 1.85 volume-percent protein raise the FAI by the
identical 5 HU. Both signs are correct for inflammation — adipocytes shrink, so less triglyceride
and more protein-bearing cytoplasm — so the real shift is a **mixture of the two, and both push HU
the same way**.

**Step 2 — one detection limit per axis, in HU.** Push each fraction's region-level error through
its own lever:

$$
\delta_{\mathrm{HU}}^{(l)} = \operatorname{RMSE}(f_l)\,\bigl|p_l - p_w\bigr| = 0.023923 \times 111.69 = 2.67\ \mathrm{HU},
\qquad\qquad (24)
$$
$$
\delta_{\mathrm{HU}}^{(p)} = \operatorname{RMSE}(f_p)\,\bigl|p_p - p_w\bigr| = 0.005285 \times 270.58 = 1.43\ \mathrm{HU}.
\qquad\qquad (25)
$$

The protein axis has the **smaller** HU detection limit despite protein being the harder fraction in
relative terms — its lever is 2.4× longer, which more than repays its narrower range. A detection
limit is the *smallest* resolvable change, not the largest: a shift under 2.67 HU on the lipid axis
is indistinguishable from error, and larger shifts are easier.

**Step 3 — the margin, and its worst direction.** Along each pure axis the signal-to-noise ratio of
the measurement is

$$
S_l = \frac{5}{2.67} = 1.87 ,
\qquad
S_p = \frac{5}{1.43} = 3.50 .
\qquad\qquad (26)
$$

A real shift is a mixture. If a fraction $\alpha$ of the 5 HU is carried by lipid and $1-\alpha$ by
protein, the two independent measurements combine in quadrature, $S(\alpha)^2 = (\alpha S_l)^2 +
((1-\alpha)S_p)^2$, which is minimised at $\alpha^\star = S_p^2/(S_l^2+S_p^2) = 0.78$:

$$
\frac{1}{S_{\min}^{2}} = \frac{1}{S_l^{2}} + \frac{1}{S_p^{2}}
\qquad\Longrightarrow\qquad
S_{\min} = \frac{S_l S_p}{\sqrt{S_l^2 + S_p^2}}
= \frac{1.87 \times 3.50}{\sqrt{1.87^2+3.50^2}} = 1.65 .
\qquad\qquad (27)
$$

Splitting a fixed HU budget across two channels drops each component below its own threshold, and
quadrature does not repay the loss, so the mixed direction is the hard case. **The margin is
1.65–3.50× depending on which way the composition moves, and 1.65× is the number to quote.**

**Step 3b — what the FAI cannot do, and this can.** The displacements

$$
(\Delta f_l, \Delta f_p) = (-0.0448,\ 0)
\qquad\text{and}\qquad
(\Delta f_l, \Delta f_p) = (0,\ +0.0185)
$$

produce the *same* 5 HU and are therefore the same FAI reading, but they are different physiology —
one is lipid depletion, the other a protein-bearing cytoplasm fraction. A single attenuation number
is one linear functional of a two-dimensional displacement, so it cannot separate them; it is not a
matter of precision. The decomposition measures both coordinates, each with its own error bar
(Step 2), which is what converts an attenuation index into a composition. **A two-material W/L fit
does not sidestep this — it is worse:** forced to $f_p = 0$, it must absorb any true protein change
into a spurious water/lipid shift, and by the 2.4× lever ratio it will over-report that shift by
roughly that factor.

**Step 4 — how many ROIs to separate two groups.** For two group means of $n$ ROIs each, separation
at the 95 % level requires

$$
\frac{S}{\sqrt{2/n}} \;\ge\; 1.96
\qquad\Longrightarrow\qquad
n \;\ge\; 2\left(\frac{1.96}{S}\right)^{2}
= \begin{cases}
2\,(1.96/3.50)^2 = 0.63 & \text{pure protein } (S_p)\\
2\,(1.96/1.65)^2 = 2.82 & \text{worst mixture } (S_{\min})
\end{cases}
\qquad\qquad (28)
$$

since the difference of two means carries $\sqrt2$ times the single-mean error. **$n \ge 3$ ROIs per
group in the worst direction** (1 in the best): a *cohort* comparison is comfortable, a
*single-patient* call is not, since one ROI gives $S_{\min} = 1.65\sigma$, or $p = 0.099$
two-sided.

**Which threshold applies.** $k = 1.96$ is the 95 % two-sided quantile for hypothesis testing on
known error bars at a known location. The Rose criterion $\mathrm{SNR} \ge 3$–5 covers a different
task — visual search for a lesion of unknown position — so it is the wrong bar here, but its price
is:

| criterion | task | $n$ per group |
|---|---|---|
| $k = 1.96$ | 95 % two-sided, two group means | **3** |
| $k = 3$ | Rose, conservative | 7 |
| $k = 5$ | Rose, strict | 19 |

**Step 5 — how much of that error is noise?** A pericoronary ROI is the radial fat layer of
thickness $d$ around a vessel of diameter $d$, over a length $L$. Its area is exactly

$$
A \;=\; \pi\left[\left(\tfrac{3d}{2}\right)^{2} - \left(\tfrac{d}{2}\right)^{2}\right]
\;=\; 2\pi d^{2},
\qquad
V \;=\; 2\pi d^{2} L .
\qquad\qquad (29)
$$

For a proximal RCA, $d = 3.5$ mm and $L = 40$ mm give $V = 2\pi(3.5)^2(40) = 3079\ \mathrm{mm^3}$.
At $0.4 \times 0.4 \times 0.5\ \mathrm{mm}$ voxels ($0.08\ \mathrm{mm^3}$), and keeping the
$\eta = 60\%$ of voxels far enough from the boundary to be partial-volume-clean (§5.5),

$$
N \;=\; \eta\,\frac{V}{v} \;=\; 0.6 \times \frac{3079}{0.08} \;=\; 23\,100,
\qquad
n_{\text{eff}} \;=\; \frac{N}{2.1} \;=\; 11\,000 .
\qquad\qquad (30)
$$

The standard error of the ROI mean on each fraction, and its HU equivalent through that fraction's
lever, using the per-voxel $\sigma_{f_l} = 0.196$ and $\sigma_{f_p} = 0.046$ of §5.4:

$$
\operatorname{SEM}(f_l) = \frac{0.196}{\sqrt{11\,000}} = 0.0019
\;\Rightarrow\; 0.0019 \times 111.7 = 0.21\ \mathrm{HU},
\qquad\qquad (31)
$$
$$
\operatorname{SEM}(f_p) = \frac{0.046}{\sqrt{11\,000}} = 0.00044
\;\Rightarrow\; 0.00044 \times 270.6 = 0.12\ \mathrm{HU}.
\qquad\qquad (32)
$$

Per-voxel speckle averages down as $\sqrt{n_{\text{eff}}}$, with $n_{\text{eff}} < N$ only because
the two energies share noise. Combining the two axes as in Step 3 gives
$S^{\text{noise}}_{\min} = 21$, a **noise-only detection limit of $5/21 = 0.24$ HU**.

**Step 6 — the verdict.** Put the worst-direction limits side by side. Total error gives
$5/S_{\min} = 5/1.65 = 3.03$ HU; noise alone gives 0.24 HU:

$$
\underbrace{0.24\ \mathrm{HU}}_{\text{noise only}}
\;\ll\;
\underbrace{3.03\ \mathrm{HU}}_{\text{total error}}
\;<\;
\underbrace{5\ \mathrm{HU}}_{\text{effect}},
\qquad
\frac{3.03}{0.24} = 13 .
\qquad\qquad (33)
$$

Noise contributes **13× less** than the total error. Averaging a realistic pericoronary ROI has
already driven photon noise to 0.24 HU, a factor of 21 below the effect — so **noise is not what
limits 5 HU detection; systematic accuracy is.** The 3.03 HU floor is calibration-surface error and
partial-volume bias (§5.5), and it is the only term worth attacking. Concretely: a denoising
improvement of 2× buys 0.1 HU and changes nothing, while removing the −10.5 % composition bias of
§5.5 would move the floor by more than the entire noise budget. This also settles the dose question
from the other side: the low-dose study (`scratch/wlp_lowdose.jl`) shows the scan can be run at
$\div 4.25$ the shipped mA — $\sigma_{70}$ from 9.7 to 19.8 HU, a conventional-CT noise level — for
about one percentage point of $R^2$, because the term it inflates is already 13× below the binding
one.

**Step 6b — the same margin on the whole-triangle stress test.** Steps 2–4 are anchored on the
physiological RMSE. The levers $|p_l| = 111.69$ and $|p_p| = 270.58$ HU are endpoint constants, not
statistics, so re-anchoring on the spanning set moves the whole margin with the RMSE and with
nothing else:

| quantity | **physiological set** (Steps 2–6) | spanning set |
|---|---|---|
| $\operatorname{RMSE}(f_l)$, delivered | **0.023923** | 0.023616 |
| $\operatorname{RMSE}(f_p)$, delivered | **0.005285** | 0.006795 |
| $\delta_{\mathrm{HU}}^{(l)}$, eq. (24) | **2.67 HU** | 2.64 HU |
| $\delta_{\mathrm{HU}}^{(p)}$, eq. (25) | **1.43 HU** | 1.84 HU |
| $S_l$ / $S_p$, eq. (26) | **1.87 / 3.50** | 1.90 / 2.72 |
| $S_{\min}$, eq. (27) | **1.65** | 1.56 |
| total-error floor $5/S_{\min}$, eq. (33) | **3.03 HU** | 3.22 HU |
| $n$ per group at $k = 1.96$, eq. (28) | **3** | 4 |

Both columns propagate the measured RMSE without intermediate rounding.

**The physiological advantage is entirely in the protein channel.** On $f_l$ the two sets are a
dead heat — 0.023923 vs 0.023616, so $\delta_{\mathrm{HU}}^{(l)}$ is 2.67 HU physiological against
2.64 HU spanning, i.e. marginally *worse*. The whole of the improvement in $S_{\min}$ comes from
$\operatorname{RMSE}(f_p)$, 0.005285 vs 0.006795, which is 22 % lower and rides the 2.4× longer
protein lever. This is worth naming because it is not what an earlier revision of this section said:
written against the previous composition generator, it attributed the better physiological margin to
the delivered estimator being "slightly more accurate inside the adipose band" in general. It is not
more accurate on lipid; it is more accurate on protein, whose physiological range is narrow.

**$S_{\min} = 1.65$ is the margin for pericoronary fat**; $S_{\min} = 1.56$ is its whole-triangle
stress-test counterpart. The difference is small and does not change the conclusion: $n \ge 3$
rather than 4 ROIs per group, still a cohort comparison and still not a single-patient call. Neither
column re-opens Step 6's verdict — the noise floor of 0.24 HU is set by $\sigma_{f_l}$,
$\sigma_{f_p}$ and $n_{\text{eff}}$, none of which depend on the composition distribution, so
systematic accuracy remains the binding term either way.

**Why the round-trip HU residual is the wrong metric.** Mapping each ROI's delivered decode back to
HU and comparing against the truth-composition HU gives a much flattering-looking number — at
150 keV, **100 % of ROIs under 5 HU on both sets**, mean 2.16 HU physiological and 1.61 HU spanning.
Read naively that says the method already resolves the 5 HU margin outright, on every ROI. It does
not. That statistic is **not** the detection limit, because it lives in HU space: the triangle of
(7) is a near-collinear sliver
($\operatorname{cond} G = 16.9$), so a composition error along its degenerate direction changes the
predicted HU almost not at all. It stays small even when $f_l$ is wrong. Detectability must be
computed in the fraction domain and converted to HU at the end (Steps 1–3), not measured as an HU
residual.

---

## 7. Why 70/150 keV

The endpoints, and hence $\operatorname{cond}(G)$, are set by the VMI energies. The `WLP_PAIR` knob
was added to test the intuition that a *wider* energy split should decompose *better*:

| pair | $p_l$ (HU) | $p_p$ (HU) | $\operatorname{cond}(G)$ |
|---|---|---|---|
| 40 / 70 keV | (−212.7, −111.7) | (+204.2, +270.6) | 4.76 |
| **70 / 150 keV** | (−111.7, −81.2) | (+270.6, +290.1) | **16.86** |

The 70/150 pair is **3.5× worse-conditioned** — the wider split pushes both endpoints toward the
Compton plateau where the two energies see nearly the same contrast, flattening the triangle. Naively
that predicts worse fractions. Yet the pooled ROI CCCs are statistically tied between the two pairs
(both ≥ 0.99 on the spanning set, at a true $f_l$ spread of $s_f = 0.241$). The resolution: at the ROI level, $\sqrt N$ averaging over a ~380-voxel core beats the
per-voxel variance down below the accuracy that matters, so conditioning stops being the binding
constraint — the surface fit and the recon fidelity are. 70/150 keV is chosen as the canonical pair
because those VMI energies are what real dual-source and photon-counting systems deliver cleanly (40
keV VMIs are noisier and less standard on deployed scanners), and the conditioning penalty is paid in
per-voxel speckle — which the map's TV step is there to absorb — not in pooled accuracy. The 40 keV
constants are kept in the code for reference but are not the deployed pair.

---

## 8. What the code does *not* do — and where numbers stop transferring

Honesty for publication requires stating the gap between the design plan
(`docs/create-a-new-project-immutable-brooks.md`) and the delivered notebook, because they diverged
during revision.

**The Bayesian MAP in the plan is not the estimator that runs.** The plan specifies a maximum a
posteriori solve — a $\text{Normal}(f_w)\cdot\text{Normal}(f_l)\cdot\text{Gamma}(f_p)$ adipose prior
against a Gaussian data term, minimised by Newton iteration, with a `PRIOR_MODE` switch over
$\{$free, broad, gamma, fwl-closed$\}$. **That solver was never written.** The notebook carried a
prior object (`BayesPrior` / `bayes_prior_broad`) that nothing consumed — no Newton step, no
posterior, no `PRIOR_MODE` branch anywhere on the delivered path — and it has been **deleted**. Dead
scaffolding in a document that claims reproducibility is a liability, not a placeholder. What
produces every number in this document is the **empirical calibration surface** of (9)–(10) —
a discriminative least-squares map from HU to fractions — cleaned by the §5.4 Huber-TV. The Woodard
KDE (`draw_wlp`) survives the deletion with a different and load-bearing job: it generates the
physiological test set of §4, where the deployment-relevant accuracy of §6 is measured. It is a
composition *generator*, not a prior, and no term of it enters any estimator. A reader should treat
the WLP estimator as **calibration-based, not Bayesian**; a MAP claim would require writing the
solver, not wiring up what used to be there.

An earlier revision of this section claimed the prior's "only surviving role is *generative*: it
draws the physiological calibration compositions". That was wrong twice over: the calibration
compositions come from `diverse_comps`, not the KDE, and the KDE draw that did exist fed nothing at
all. §4 now states the generator of each set explicitly.

**The map's regulariser is TV, not a learned prior.** The coupling of (17) is a hand-set Huber-TV
($\lambda, \varepsilon$ fixed, not fit), so the "prior" on the map is a smoothness assumption, not
the adipose distribution. It is deliberately boundary-agnostic; the ground-truth-pooled comparison
map (figs 3–4) is shown only to quantify what a boundary would buy, not as a deliverable.

**The README is stale.** The committed `README.md` describes an earlier run — 40 keV, ø28 mm rods,
97 ROIs, and an old CCC table. The current pipeline is 70/150 keV, ø19.9 mm inserts, 52 calibration
cores plus two held-out 129-ROI test sets — spanning and physiological — with the metrics of §6.
Trust this document and the cached sims over the README.

**Every scanner-specific number is a property of this simulation.** The endpoints are spectrum
averages that this bowtie-free `:dd_fast` EICT geometry produces; the noise levels
($\sigma_{70}\approx9.7$, $\sigma_{150}\approx2.2$) and $\rho = 0.787$ are this acquisition's; the
surface coefficients are fit to them. On a real Canon/Siemens/photon-counting system the *recipe*
transfers — endpoints from co-located rods, three surfaces from known mixtures, σ and ρ from repeat
scans, then decode + TV — but **none of the numbers do**. They must be re-measured per system, as in
the sibling `calibration_comparison.md`.

**Deploying on another scanner.** Two slots are re-measured, and they multiply through (16),
$\sigma_f^2 = \nabla f^{\mathsf T}\Sigma\,\nabla f$:

1. **$\Sigma$** — $\sigma_{70}$, $\sigma_{150}$, $\rho$ from *uniform* regions of the patient's own
   images. No known composition, hence no phantom — but not optional: it sets the reported
   $\sigma_f$, the TV weight $w = 1/\sigma_f^2$, and the §5.3 metric. It is also the most
   protocol-sensitive part of the model ($\rho = 0.787$ here, 0.43 measured on a real NAEOTOM).
2. **$Q = [\,q_l \mid q_p\,]$** — the endpoints, from rods of *known composition* on the patient
   protocol: solve $m = f_l q_l + f_p q_p$ per channel, four numbers, no intercept; water is
   $(0,0)$ by the vendor calibration. An endpoint is the spectrum average of (1), so a new $h(E)$
   can only be measured, never computed.

Then decode $\theta = Q^{-1}m$ and propagate (16). **`poly2` is not a third thing to refit.** Its
linear part reproduces the *measured* $Q^{-1}$ to three decimals but the NIST $G^{-1}$ only to 15 %,
and $Q^{-1}$ alone scores $f_l$/$f_p$ RMSE 0.0238 / 0.0055 against the surface's 0.0213 / 0.0052 —
the 18 coefficients re-derive the 4 endpoints for ~10 % of scatter, consistent with §5.1's
$O(10^{-5})$ curvature. Effective endpoints here are $q_l = (-111.76, -76.76)$ and
$q_p = (257.74, 280.07)$ against NIST $(-111.69, -81.21)$ and $(270.58, 290.10)$; the shift is
**anisotropic**, so no scalar gain or per-channel offset absorbs it. Full inventory in
`docs/wlp_transfer_checklist.md`.

**Scope of ground truth.** All accuracy claims are *simulation-vs-simulation*: the truth is the
composition painted into the phantom, recovered through a forward+inverse both written here. This
validates the estimator's math and the recon's fidelity (§2.5); it does **not** validate against
physical phantoms or patients, which is future work.

---

## 9. Reproducing every number

The five cached simulation outputs are the source of truth for this document:

```
data/wlp_sim_cache_70_150.jls    # 4 calibration sims  -> .calrois (52 cores)
data/wlp_test_cache_70_150.jls   # 5 circular test sims -> .testrois (65)
data/wlp_sect_cache_70_150.jls   # 4 sector test sims  -> .sectrois (64)
data/wlp_phys_cache_70_150.jls   # 5 circular + 4 sector physiological sims -> .physrois (129)
data/wlp_int_cache_70_150.jls    # size series          -> .isims (r = 4,6,9,12 mm)
```

Each ROI record carries the eroded-core voxel HU (`v_lo`, `v_hi` — the 70 and 150 keV channels),
the core-mean HU (`m_lo`, `m_hi`), within-core σ (`s_lo`, `s_hi`), the true
fractions (`fw`, `fl`, `fp`), and the label. The `_70_150` caches were written by **Julia 1.12**
(serialization data-version 30); a Julia ≥ 1.12 is required to `deserialize` them (1.11 reads only
up to version 26).

The endpoints and $\operatorname{cond}(G)$ come from NIST XCOM cross-sections via
`XrayAttenuation.jl` **v0.3.2** — `linear_attenuation_coeff(material, E·keV)` is a log-log
interpolation of the per-element total-with-coherent mass-attenuation table, combined by mass
fraction and scaled by density, exactly as (1) and (4) use it. Endpoints, all fit coefficients, the
worked decode, the σ_f propagation, the detectability floor, and the integrated-HU series in this
document were regenerated directly from these five caches.

The notebook's own summary cell, rendered on load above its §8, reports the same fields. They are
listed here as a checklist rather than quoted, because the notebook renders them as Markdown and
prints no single diagnostic line:

| field | value | where the notebook reports it |
|---|---|---|
| calibration | $n = 52$, $R^2(f_w\ \text{fit}) = 0.996$, $\rho = 0.79$ | summary cell, line 1 |
| $\operatorname{cond}(G)$ | 16.9 | §8 conclusion cell |
| physiological set | $n = 129$ (65 circular + 64 sector), true $f_l$ sd $0.099$ | summary cell, held-out paragraph |
| spanning set | $n = 129$ (65 circular + 64 sector), true $f_l$ sd $0.241$ | summary cell, held-out paragraph |
| spanning ROIs inside the physiological 95 % box | 26 / 129 | summary cell, held-out paragraph |
| delivered estimator | $\lambda = 12.12$, simplex `:once` | summary cell, held-out paragraph |
| integrated-HU recovery | 111–118 % vs naive 94–107 % | §5.5 table, this document |

Earlier revisions of this section printed a fenced `PAIR 70/150 keV …` block and claimed it was the
line the notebook prints on load. No such line exists anywhere in `wlp_decomposition.jl` — the claim
was unfalsifiable because its subject did not exist — so it has been replaced by the checklist above
rather than re-fabricated. Every value in that checklist is reproduced in §4, §6 or §7 of this
document with its source stated.



