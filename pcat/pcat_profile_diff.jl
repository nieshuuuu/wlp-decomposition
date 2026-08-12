# Difference estimator against a uniform-fat calibration acquisition — the decisive factorization.
#
# Three generations of forward-modelled partial-volume correction (binary GTM, fractional+DoG,
# measured-kernel) plateaued at 4.8-11 HU rms: at the wall (+130 HU contrast) and the lung
# (−650 HU) a few percent of unmodelled response — FBP shift-variance, angular streaks, chain
# nonlinearity — is tens of HU. The fix is to CANCEL those contrasts instead of modelling them:
#
#   reference acquisition = the IDENTICAL phantom, chain, and noise seed, with every fat cell set
#   to one known uniform composition u  (pcat_ct/uniform_fat_composition.csv -> pcat_acq_uniform.jls)
#
#   m_i − m_i^ref = Σ_{r ∈ fat} (t_r − t_u) · W[i, r]
#
# All non-fat anatomy and its spill cancel EXACTLY (the chain is linear in the recon and the fat
# perturbation is ±15 HU — far inside its linear range); the remaining mixing is fat↔fat at ±15 HU
# contrast, so any reasonable kernel model is now second-order: kernel error × 15 HU instead of
# × 650. A σ sensitivity sweep is printed to demonstrate exactly that.
#
# Honesty notes: (1) the shared noise seed makes photon noise cancel too — a real scanner pays
# √2·sem instead, but the DETERMINISTIC chain structure (the term that dominated v1-v3) cancels
# for a physical calibration phantom as well; this is standard reference-phantom practice.
# (2) The fat ground truth never enters: the reference composition is a design choice, and W
# comes from geometry + a nuisance kernel the answer is insensitive to.
import CairoMakie as CM
using Statistics: mean
using LinearAlgebra: qr
using Printf: @printf
include(joinpath(@__DIR__, "pcat_common.jl"))

const D = pcat_load(get(ENV, "PCAT_ACQ", "pcat_acq_shell.jls"))
const DR = pcat_load(get(ENV, "PCAT_ACQ_REF", "pcat_acq_uniform.jls"))
const MODEL = pcat_model()
const ERODES = [parse(Int, e) for e in split(get(ENV, "PCAT_PVC_ERODES", "0,2,4"), ",")]
D.slab == DR.slab || error("actual and reference acquisitions carry different phantoms")

m3full = pcat_label_grid(D)
ZR, plateau = pcat_valid_z(D, m3full; trim = 1)
lab = m3full
H70 = Float64.(D.hu_lo); H150 = Float64.(D.hu_hi)
R70 = Float64.(DR.hu_lo); R150 = Float64.(DR.hu_hi)

function cell_of(l)
    88 <= l <= 107 && return ("healthy", l - 87)
    108 <= l <= 127 && return ("diseased", l - 107)
    if 40 <= l <= 75
        k = K - div(l - 40, 6); i = mod(l - 40, 6) + 1
        return (VGROUP[VESSELS[i]], k)
    end
    nothing
end
const CELLS = [(g, k) for g in ("healthy", "diseased") for k in 1:NSHELL]
cellidx = Dict(c => i for (i, c) in enumerate(CELLS))

# uniform reference truth — from the reference acquisition's own gt (all cells identical)
uref = unique(values(DR.gt))
length(uref) == 1 || error("reference gt is not uniform: $(length(uref)) distinct compositions")
const TU70_TH = huof(wlpmat(uref[1]...), 70.0)
const TU150_TH = huof(wlpmat(uref[1]...), 150.0)

# ── cancellation floor: the difference field far from any fat ─────────────────────────
const HAS29 = haskey(DR.gt, 29)   # reference uniformized the >20 mm fat too
lut = let v = zeros(Int16, 256)
    for l in 0:255
        c = cell_of(l)
        c !== nothing && (v[l + 1] = Int16(cellidx[c]))
    end
    v[29 + 1] = Int16(41)         # label 29 as its own region; solved only when HAS29
    v
end
FRAC = pcat_frac_counts(D, lut, 41)
fat_occ = falses(size(lab))
for r in 1:41
    F = FRAC[r]
    @inbounds for c in eachindex(F)
        F[c] != 0x00 && (fat_occ[c] = true)
    end
end
DFAT = sqrt.(pcat_edt3sq(fat_occ, PX_MM, DZ_MM))
const CTR = (size(lab, 1) + 1) / 2
inFOV(c) = hypot((c[1] - CTR) * PX_MM, (c[2] - CTR) * PX_MM) < 70.0
inZ(c) = first(ZR) <= c[3] <= last(ZR)
far = [c for c in CartesianIndices(lab) if DFAT[c] > 6.0 && inZ(c) && inFOV(c)]
d70 = [H70[c] - R70[c] for c in far]
@printf("cancellation floor (≥6 mm from fat, central): mean %+.4f HU, rms %.4f HU over %d voxels\n",
        mean(d70), sqrt(mean(abs2, d70)), length(far))

# The uniform level in CHAIN units + poly2's decode offset at the reference composition —
# canonical implementation in pcat_common.jl (shared with the map/slice figures).
ANCH = pcat_diff_anchor(R70, R150, DR.gt, lab, ZR, MODEL)
const TU70 = ANCH.TU70; const TU150 = ANCH.TU150
@printf("uniform reference: f = (%.4f, %.4f, %.4f)\n", uref[1]...)
@printf("  level, chain-measured: %.2f / %.2f HU  (theory %.2f / %.2f — the gap IS the chain bias)\n",
        TU70, TU150, TU70_TH, TU150_TH)

# ── ROIs and W (fat columns only) ─────────────────────────────────────────────────────
const NZF = [(idx = Int32[], cnt = UInt8[]) for _ in 1:41]
for r in 1:41
    F = FRAC[r]
    for (li, v) in enumerate(F)
        v != 0x00 && (push!(NZF[r].idx, Int32(li)); push!(NZF[r].cnt, v))
    end
end
FATE = Dict(e => pcat_fat_erode(lab, e).mask for e in (0, 2, 4, 6))
function cell_voxels(g, k, mask)
    labs = Int[shell_label(g, k)]
    k <= K && append!(labs, [fat_label(k, i - 1) for (i, v) in enumerate(VESSELS) if VGROUP[v] == g])
    [c for c in CartesianIndices(lab) if Int(lab[c]) in labs && mask[c] && inZ(c)]
end
function build_Wfat(rois, σxy, σz)
    W = zeros(length(rois), 41)
    A = zeros(Float64, size(lab))
    for (i, roi) in enumerate(rois)
        fill!(A, 0.0)
        for c in roi; A[c] = 1.0; end
        B = pcat_blur3(A, σxy, σz)
        @inbounds for r in 1:41
            nz = NZF[r]; s = 0.0
            for q in eachindex(nz.idx)
                s += B[nz.idx[q]] * nz.cnt[q]
            end
            W[i, r] = s / (27 * length(roi))
        end
    end
    W
end

# smooth per-group hat basis (the phantom's profile IS smooth; kills shell collinearity, no λ)
const KNOTS = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0]
function hatval(x, j)
    t = KNOTS; m = length(t)
    if x < t[j]
        j == 1 && return 1.0
        x <= t[j-1] && return 0.0
        return (x - t[j-1]) / (t[j] - t[j-1])
    else
        j == m && return 1.0
        x >= t[j+1] && return 0.0
        return (t[j+1] - x) / (t[j+1] - t[j])
    end
end
Bg = [hatval(Float64(k), j) for k in 1:NSHELL, j in eachindex(KNOTS)]
NBASE = length(KNOTS)
function solve_fat(W, m; basis = true, nvox = nothing)
    # GLS row weights: σ(Δm_i) ∝ σ_diff/√n_i, so weight each equation by √n_i. With the shared
    # seed the difference is noise-free and this is a no-op reweighting; with independent seeds
    # it stops the 30-voxel ROIs polluting the solve (OLS treated them equal to 3000-voxel ones).
    rw = nvox === nothing ? ones(size(W, 1)) : sqrt.(Float64.(nvox))
    # when the reference uniformized label 29 its difference is nonzero and must be a free
    # column, or its spill would pollute the outer shells' cancellation; with the shell-only
    # reference the column is exactly zero-signal and is dropped (previous behaviour)
    if basis
        ncol = 2NBASE + (HAS29 ? 1 : 0)
        Xs = zeros(size(W, 1), ncol)
        for i in axes(W, 1), j in 1:NBASE
            Xs[i, j]         = sum(W[i, cellidx[("healthy", k)]] * Bg[k, j] for k in 1:NSHELL)
            Xs[i, NBASE + j] = sum(W[i, cellidx[("diseased", k)]] * Bg[k, j] for k in 1:NSHELL)
        end
        HAS29 && (Xs[:, end] = W[:, 41])
        a = qr(rw .* Xs) \ (rw .* m)
        t = fill(NaN, 41)
        for k in 1:NSHELL
            t[cellidx[("healthy", k)]]  = sum(Bg[k, j] * a[j] for j in 1:NBASE)
            t[cellidx[("diseased", k)]] = sum(Bg[k, j] * a[NBASE + j] for j in 1:NBASE)
        end
        HAS29 && (t[41] = a[end])
        (t = t, res = sqrt(mean(abs2, Xs * a .- m)))
    else
        nr = HAS29 ? 41 : 40
        keep = [j for j in 1:nr if sum(abs, view(W, :, j)) > 1e-8]
        t = fill(NaN, 41)
        t[keep] = qr(rw .* W[:, keep]) \ (rw .* m)
        (t = t, res = sqrt(mean(abs2, W[:, keep] * t[keep] .- m)))
    end
end

truthHU = pcat_truth_hu(D, 70.0)
dec = pcat_decoder(MODEL)
decode_mean(h70, h150) = wlp_simplex(dec.raw(h70, h150)[2], dec.raw(h70, h150)[3])
# Single-point calibration transfer at the reference composition: the reference phantom's
# composition is a KNOWN design input (a calibration insert, not the quantity under test), so
# poly2's decode offset at that operating point is measurable and subtracted from every cell.
# Without it the anchor's own decode bias (−1.2 pp protein here) rides on every shell.
const F_OFF = ANCH.off
@printf("anchor decode offset (poly2 at the reference point): %+.2f / %+.2f / %+.2f pp\n",
        100F_OFF[1], 100F_OFF[2], 100F_OFF[3])
decode_cal(h70, h150) = collect(decode_mean(h70, h150)) .- F_OFF

const SIGMAS = [Tuple(parse.(Float64, split(p, ","))) for p in
                split(get(ENV, "PCAT_PVC_SIGMAS", "0.5,0.4;0.7,0.4;0.9,0.5"), ";")]
results = Dict{Int, Any}()
for e in ERODES
    rois = Vector{Vector{CartesianIndex{3}}}()
    for (g, k) in CELLS
        vs = cell_voxels(g, k, FATE[e])
        length(vs) >= 30 && push!(rois, vs)
        e2 = e + 2
        if haskey(FATE, e2)
            vs2 = cell_voxels(g, k, FATE[e2])
            length(vs2) >= 30 && push!(rois, vs2)
        end
    end
    md70 = [mean(H70[c] - R70[c] for c in r) for r in rois]
    md150 = [mean(H150[c] - R150[c] for c in r) for r in rois]
    nvox = [length(r) for r in rois]
    @printf("\n=== erode %d px: %d ROIs%s ===\n", e, length(rois),
            HAS29 ? " (+ label-29 free column)" : "")
    local kept
    for (σxy, σz) in SIGMAS
        W = build_Wfat(rois, σxy, σz)
        s70 = solve_fat(W, md70; nvox); s150 = solve_fat(W, md150; nvox)
        rows = NamedTuple[]
        for (i, (g, k)) in enumerate(CELLS)
            isnan(s70.t[i]) && continue
            t = D.gt[shell_label(g, k)]
            hu70 = TU70 + s70.t[i]; hu150 = TU150 + s150.t[i]
            push!(rows, (g = g, k = k, tHU = truthHU[shell_label(g, k)], hu = hu70,
                         hu150 = hu150, t = t, f = decode_cal(hu70, hu150)))
        end
        hurms = sqrt(mean([(r.hu - r.tHU)^2 for r in rows]))
        # the recovered profile lives in CHAIN units (poly2's convention); truth is theoretical
        # NIST HU. The chain's fat-level bias (TU70 − TU70_TH = −4.4 HU) separates the two — the
        # SHAPE error is the estimator's own error, judged with that measured offset removed.
        shrms = sqrt(mean([(r.hu - (r.tHU + TU70 - TU70_TH))^2 for r in rows]))
        ccs = [ccc([r.t[i] for r in rows], [r.f[i] for r in rows]) for i in 1:3]
        @printf("  σ (%.1f, %.1f): HU rms %5.2f (shape %.2f) max %5.2f | CCC W/L/P %7.4f %7.4f %7.4f\n",
                σxy, σz, hurms, shrms, maximum(abs(r.hu - r.tHU) for r in rows), ccs...)
        if (σxy, σz) == SIGMAS[2]
            for (nm, i) in (("water", 1), ("lipid", 2), ("protein", 3))
                rmse = sqrt(mean([(r.f[i] - r.t[i])^2 for r in rows]))
                bias = mean([r.f[i] - r.t[i] for r in rows])
                @printf("      %-8s RMSE %5.2f pp  bias %+5.2f pp\n", nm, 100rmse, 100bias)
            end
            results[e] = (rows = rows, ccs = ccs, hurms = hurms)
        end
    end
end

# ── figure: goal-1 panel (profile vs truth) + goal-2 scatter, at the primary σ ────────
COLG = Dict("healthy" => CM.RGBf(.20,.45,.80), "diseased" => CM.RGBf(.85,.20,.18))
fig = CM.Figure(size = (1620, 460 * length(ERODES)))
for (rowi, e) in enumerate(ERODES)
    haskey(results, e) || continue
    rows = results[e].rows
    ax = CM.Axis(fig[rowi, 1]; title = "erode $e px — recovered (chain units) vs truth",
        titlesize = 14, xlabel = rowi == length(ERODES) ? "shell (mm)" : "",
        ylabel = "HU at 70 keV", xticks = 1:2:20)
    for g in ("healthy", "diseased")
        rr = sort([r for r in rows if r.g == g]; by = r -> r.k)
        isempty(rr) && continue
        sh = [Float64(r.k) for r in rr]
        # faint dash = theoretical truth; bold dash = the SAME truth in chain units (theoretical
        # + the measured chain fat-level bias TU_meas − TU_theory). The solid recovered curve is
        # judged against the bold dash — same units; the gap between the two dashes is the
        # chain's own bias, not an estimator error.
        CM.lines!(ax, sh, [r.tHU for r in rr]; color = (COLG[g], 0.35), linewidth = 1.6,
                  linestyle = :dash)
        CM.lines!(ax, sh, [r.tHU + TU70 - TU70_TH for r in rr]; color = COLG[g],
                  linewidth = 2, linestyle = :dash)
        CM.scatterlines!(ax, sh, [r.hu for r in rr]; color = COLG[g], linewidth = 2.4,
                         markersize = 7)
    end
    rowi == 1 && CM.text!(ax, 0.02, 0.03; space = :relative, align = (:left, :bottom),
        fontsize = 10, color = :gray35,
        text = "solid = recovered (chain units)\nbold dash = truth in chain units " *
               "(offset $(round(TU70 - TU70_TH, digits=1)) HU = measured chain bias)\n" *
               "faint dash = truth, theoretical NIST HU")
    for (col, (nm, i, c)) in enumerate((("water", 1, CM.RGBf(.23,.46,.69)),
                                        ("lipid", 2, CM.RGBf(.90,.60,.10)),
                                        ("protein", 3, CM.RGBf(.76,.27,.24))))
        g = [r.t[i] for r in rows]; m = [r.f[i] for r in rows]
        lo = min(minimum(g), minimum(m)); hi = max(maximum(g), maximum(m))
        pad = 0.08 * (hi - lo) + 1e-3; L = (100 * (lo - pad), 100 * (hi + pad))
        ax2 = CM.Axis(fig[rowi, col + 1]; title = "$nm  CCC $(round(results[e].ccs[i], digits=3))",
            titlesize = 13, aspect = CM.AxisAspect(1), limits = (L, L),
            xlabel = rowi == length(ERODES) ? "truth (%)" : "", ylabel = col == 1 ? "measured (%)" : "")
        CM.lines!(ax2, [L[1], L[2]], [L[1], L[2]]; color = :gray55, linestyle = :dash)
        for grp in ("healthy", "diseased")
            sel = [j for j in eachindex(rows) if rows[j].g == grp]
            CM.scatter!(ax2, 100 .* g[sel], 100 .* m[sel]; color = (c, grp == "healthy" ? 0.95 : 0.5),
                marker = grp == "healthy" ? :circle : :utriangle, markersize = 10,
                strokewidth = 0.5, strokecolor = :white)
        end
    end
end
CM.Label(fig[0, :], "uniform-fat calibration difference estimator — non-fat anatomy and its " *
    "spill cancel exactly; fat↔fat mixing solved on a smooth radial basis (σ-insensitive)";
    fontsize = 15, font = :bold)
CM.save(joinpath(OUT, "pcat_profile_diff.png"), fig; px_per_unit = 2)
println("\nfigure -> ", joinpath(OUT, "pcat_profile_diff.png"))

open(joinpath(OUT, "pcat_profile_diff.csv"), "w") do io
    println(io, "erode,group,shell_mm,truth_HU,diff_HU70,diff_HU150,gt_water,gt_lipid,gt_protein," *
                "diff_water,diff_lipid,diff_protein")
    for e in ERODES
        haskey(results, e) || continue
        for r in results[e].rows
            println(io, "$e,$(r.g),$(r.k),$(r.tHU),$(r.hu),$(r.hu150),$(r.t[1]),$(r.t[2]),$(r.t[3])," *
                        "$(r.f[1]),$(r.f[2]),$(r.f[3])")
        end
    end
end
println("csv -> ", joinpath(OUT, "pcat_profile_diff.csv"))
