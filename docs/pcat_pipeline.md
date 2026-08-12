# The PCAT arc, end to end — pipeline map

One page: what runs in what order, what each stage produces, and which document owns its math.
Everything runs from the repo root with `~/.juliaup/bin/julia --project=. pcat/<script>.jl`;
all artifacts land in `pcat/pcat_ct/`.

```
  FEBio phantom (PCATSim.jl worktree)          Oxford clinical FAI gradient
        │  + add_distance_shells.py                     │
        │  act_kpaP40_K6shell raw, labels:              │  pcat_deconv_design.jl
        │  40–75 grown PCAT · 76–81 wall                │  (fit HU first, prior once)
        │  82–87 lumen · 88–107 healthy shells          ▼
        │  108–127 diseased · 29 pericardial fat   oxford_deconvolved_composition.csv
        └──────────────┬───────────────────────────────┘
                       ▼
              pcat_ct_sim.jl sim            ~15 min Metal GPU; 80/140 kVp EICT
                       │                    → Cong water/iodine → FDK FBP
                       │                    → VMI 70/150 keV (the chain
                       │                    wlp_model_70_150.toml was fitted on)
        ┌──────────────┴────────────────┐
        ▼                               ▼
  pcat_acq_shell.jls              pcat_acq_uniform.jls
  (actual acquisition)            (uniform-fat reference twin — same seed;
        │                          PCAT_COMPOSITION_CSV + PCAT_SIM_CACHE)
        │                               │
        ├───────────── MMD line ────────┼───── clinical FAI line ──────┐
        ▼                               ▼                              ▼
  pcat_20layer.jl [erode]         pcat_profile_diff.jl          pcat_clinical_roi.jl
  poly2 + Huber-TV readout        difference estimator          pcat_radial_profile.jl
  erode 8 · shells ≥3 · n≥500     CCC 0.992–0.999               pcat_rca1_proximal.jl
        │                               │                       gate [−190,−30]
        ▼                               ▼                              ▼
  pcat_20layer*.{csv,png}         pcat_profile_diff.{csv,png}   FAI curves, sector figs
```

## Stages

| stage | script(s) | produces | math SSoT |
|---|---|---|---|
| 0 · phantom | `PCATSim.jl` worktree `feat/febio-fat-growth`; `scripts/febio_exploration/add_distance_shells.py` | `act_kpaP40_K6shell_640x640x348_uint8.raw` | — (phantom history: FEBio memories) |
| 1 · composition design | `pcat_deconv_design.jl` | `oxford_deconvolved_composition.csv` — Gaussian profile `T(r) = A + B·exp(−r²/2s²)`, fit-HU-first, adipose prior applied once | `pcat_deconv_design_math.md` |
| 2 · CT simulation | `pcat_ct_sim.jl sim` | `pcat_acq_shell.jls` (select via `PCAT_ACQ`); reference twin `pcat_acq_uniform.jls` | chain math = `wlp_decomposition_math.pdf` §2 (same chain, XCAT constants) |
| 3a · MMD readout | `pcat_20layer.jl [erode]`, sweep `pcat_penalty_sweep.jl`, view `pcat_erode_view.jl` | `pcat_20layer*.{csv,png}` — canonical: erode 8, shells ≥ 3, n ≥ 500 | why erode 8: `pcat_pve_diagnosis_math.md` · penalty family: `continuous_penalty_design.md` |
| 3b · clinical FAI | `pcat_clinical_roi.jl`, `pcat_radial_profile.jl`, `pcat_rca1_proximal.jl` (+`_figs`) | FAI radial curves, 8-sector analysis | construct bias & azimuthal artifact: `pcat_pve_diagnosis_math.md` (last section) |
| 3c · maps & export | `pcat_maps.jl`, `pcat_slices.jl`, `pcat_export_clinical.jl`, `pcat_wlp_accuracy.jl` | decoded-fraction maps, slice montages, clinical export | — |
| 4 · difference estimator | `pcat_profile_diff.jl`; recovered-map figures `pcat_maps_recovered.jl`, `pcat_slices_recovered.jl` | `pcat_profile_diff.{csv,png}` — CCC 0.992–0.999 at erode 0/2/4 | `pcat_profile_diff_math.md` |
| 4′ · forward-PVC controls | `pcat_profile_pvc.jl`, `pcat_profile_gtm{,2,3}.jl`, `pcat_profile_ffd.jl` | the ladder that plateaued at 4.8–11 HU rms — kept runnable as controls | `pcat_profile_diff_math.md` (why they could not get there) |

## Two lines, never mixed

- **MMD line** = geometric partial-volume avoidance (erode the fat mask), **no adipose gate** —
  gating on measured HU and then scoring that measurement is circular.
- **Clinical FAI line** = the `[−190, −30]` HU gate, which *is* part of the FAI definition.
- Erode the whole-cuff mask, then intersect with each subring — not each subring separately.

## Shared infrastructure

- `pcat_common.jl` — grid constants (512² @ 0.352 mm, 40 × 1 mm), valid-z (myocardium plateau),
  decode, erosion/EDT, fractional occupancy, blur, CCC, standard error; `OUT = pcat/pcat_ct/`.
- `pcat_orient.jl` — orientation SSoT (`to_clinical_z`, `disp`); label map and both VMIs must be
  flipped by the same call. Never `permutedims`.
- `wlp_tv.jl` — the delivered Huber-TV reader (`PCAT_TV_PENALTY`/`PCAT_TV_LAMBDA`/`PCAT_TV_ITERS`).
- `wlp_model_70_150.toml` — the poly2 calibration surface, fitted on the QRM arc
  (`wlp_decomposition_math.pdf`); the PCAT chain reproduces its acquisition.

## Load-bearing environment knobs

| knob | default | what it selects |
|---|---|---|
| `PCAT_ACQ` | `pcat_acq_shell.jls` | which cached acquisition downstream scripts read |
| `PCAT_ACQ_REF` | `pcat_acq_uniform.jls` | the reference twin (difference estimator) |
| `PCAT_COMPOSITION_CSV` / `PCAT_SIM_CACHE` | — | override composition / cache name at sim time (how the reference was made) |
| `PCAT_SEED` | 4242 | acquisition noise seed — one fixed seed per acquisition; differ it between actual and reference for the independent-noise variant |
| `PCAT_PROFILE_MODEL` | `gauss` | composition-design profile family (`exp` = archived reference) |
| `ERODE` / `PCAT_SHELL_MIN` / `PCAT_NMIN_STAT` | 8 / 3 / 500 | the 20-layer deliverable rule |
| `PCAT_TV_PENALTY` / `PCAT_TV_LAMBDA` | `huber` / 12.12 | penalty family (`l2_2nd` @ 1e4 = never-worse alternative) |
| `PCAT_PVC_ERODES` | `0,2,4` | difference-estimator ROI depths |

Non-default 20-layer settings auto-suffix outputs (`_e{E}_s{S}_n{N}`) so sweeps never clobber the
canonical run. Changing the phantom truth ⇒ regenerate **both** acquisitions (same seed).

## Document map

| question | document |
|---|---|
| how does the calibration surface / noise model / TV reader work? | `wlp_decomposition_math.pdf` (QRM arc, §1–§9) |
| how was the phantom's composition designed from the Oxford curve? | `pcat_deconv_design_math.md` |
| why does QRM-quality collapse here, and why does erode 8 fix it? | `pcat_pve_diagnosis_math.md` |
| why is the FAI construct biased / azimuthally artifact-prone? | `pcat_pve_diagnosis_math.md` (last section) |
| does the penalty family matter? | `continuous_penalty_design.md` |
| how does the difference estimator reach CCC > 0.99? | `pcat_profile_diff_math.md` |
| what transfers to a real scanner? | `wlp_transfer_checklist.md` + honesty sections of the above |
