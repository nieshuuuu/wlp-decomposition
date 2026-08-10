# Geometric-transfer-matrix (GTM) recovery of the per-shell HU pair — Rousset's PET partial-
# volume correction, transplanted to the one place it is exact: a phantom whose label map is
# known and whose reconstruction is LINEAR.
#
#   measured mean over ROI_i:  m_i = Σ_r t_r · W[i,r],   W[i,r] = mean_{ROI_i}( PSF ∗ 1_region_r )
#
# The recon maps materials to HU linearly, so the mixing of region means through the point spread
# is exactly linear — the nonlinearity of this pipeline lives ONLY in the poly2 decode, which is
# applied AFTER the GTM solve, at the recovered cell means (decode-at-mean, the DECT reporting
# convention). This factorization is what per-voxel erosion cannot achieve: it recovers shells the
# erosion empties, and it removes spill-in from wall (+43 HU) and lung (-741 HU) instead of
# discarding the contaminated voxels.
#
# Unknowns: the 40 (group, shell) fat cells, per energy. Non-fat regions enter with their KNOWN
# theoretical HU (wall = muscle, lumen = blood, lung, ...) and are moved to the right-hand side.
# The PSF is a separable Gaussian (σ_xy, σ_z) calibrated by least-squares residual on an
# OVERDETERMINED system (each cell contributes an eroded-interior row AND a boundary-band row) —
# the calibration never sees the fat ground truth, so there is no inverse crime.
import CairoMakie as CM
using Statistics: mean
using LinearAlgebra: qr, I
using Printf: @printf
include(joinpath(@__DIR__, "pcat_common.jl"))

const D = pcat_load(get(ENV, "PCAT_ACQ", "pcat_acq_shell.jls"))
const MODEL = pcat_model()
const ERODES = [parse(Int, e) for e in split(get(ENV, "PCAT_PVC_ERODES", "0,2,4"), ",")]

# ── label grid on the FULL z extent (blur mass must not be clipped at the valid-z window) ──
m3full = pcat_label_grid(D)
ZR, plateau = pcat_valid_z(D, m3full; trim = 1)
H70F = Float64.(D.hu_lo); H150F = Float64.(D.hu_hi)
@info "valid z $ZR (plateau $(round(plateau, digits = 1)) HU); blurring on full 1:$(size(m3full,3))"

# ── regions: 40 fat cells (subrings pooled with shells by (group, k)) + non-fat tissues ──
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

# non-fat regions with their theoretical HU (the same material table as pcat_radial_profile.jl)
const M = BS.XA.Materials
huof70(m) = huof(m, 70.0); huof150(m) = huof(m, 150.0)
NONFAT = [("air", l -> l == 0, M.air), ("soft", l -> l == 1, M.softtissue),
          ("cartilage", l -> l == 2, M.cartilage),
          ("bone", l -> l in (3, 5, 8, 9), M.corticalbone),
          ("muscle", l -> l == 4, M.muscle), ("lung", l -> l == 6, M.lung),
          ("liver", l -> l == 10, M.liver), ("kidney", l -> l == 11, M.kidney),
          ("spleen", l -> l == 12, M.spleen), ("myocardium", l -> 15 <= l <= 18, M.heart),
          ("blood", l -> (19 <= l <= 22) || l == 28, M.wholeblood),
          ("adipose29", l -> l == 29, M.adipose),
          ("wall", l -> 76 <= l <= 81, M.muscle), ("lumen", l -> 82 <= l <= 87, M.wholeblood)]

# region id per voxel: 1..40 = fat cells, 41.. = non-fat, 0 = none (shouldn't happen)
REG = zeros(Int16, size(m3full))
for c in CartesianIndices(m3full)
    l = Int(m3full[c])
    cell = cell_of(l)
    if cell !== nothing
        REG[c] = Int16(cellidx[cell])
    else
        for (j, (_, sel, _)) in enumerate(NONFAT)
            sel(l) && (REG[c] = Int16(40 + j); break)
        end
    end
end
const NR = 40 + length(NONFAT)
t_nf70 = [huof70(m) for (_, _, m) in NONFAT]; t_nf150 = [huof150(m) for (_, _, m) in NONFAT]

# ── separable Gaussian blur of every region indicator, W accumulation ─────────────────
gauss1d(σpx) = σpx <= 1e-6 ? [1.0] :
    (r = ceil(Int, 4σpx); k = [exp(-0.5 * (x / σpx)^2) for x in -r:r]; k ./ sum(k))
function conv_axis!(dst, src, k, ax)
    r = (length(k) - 1) ÷ 2
    n = size(src, ax)
    fill!(dst, 0.0)
    for (o, kv) in zip(-r:r, k)
        kv == 0 && continue
        lo = max(1, 1 - o); hi = min(n, n - o)
        if ax == 1
            @views dst[lo:hi, :, :] .+= kv .* src[lo+o:hi+o, :, :]
        elseif ax == 2
            @views dst[:, lo:hi, :] .+= kv .* src[:, lo+o:hi+o, :]
        else
            @views dst[:, :, lo:hi] .+= kv .* src[:, :, lo+o:hi+o]
        end
    end
    dst
end

"""W[i, r] for every ROI i and region r at PSF (σxy, σz) mm: blur each ROI indicator once and
inner-product against the (unblurred) region map — ⟨1_ROI, G∗1_r⟩ = ⟨G∗1_ROI, 1_r⟩ since G is
symmetric, and there are fewer distinct regions than ROIs, so blur the ROIs."""
function build_W(rois, σxy, σz)
    kxy = gauss1d(σxy / PX_MM); kz = gauss1d(σz / DZ_MM)
    W = zeros(length(rois), NR)
    A = zeros(Float64, size(REG)); B = similar(A)
    for (i, roi) in enumerate(rois)
        fill!(A, 0.0)
        for c in roi; A[c] = 1.0; end
        conv_axis!(B, A, kxy, 1); conv_axis!(A, B, kxy, 2); conv_axis!(B, A, kz, 3)
        @inbounds for c in eachindex(REG)
            r = REG[c]
            r > 0 && (W[i, r] += B[c])
        end
        W[i, :] ./= length(roi)
    end
    W
end

# ── ROIs: per cell, an eroded-interior row and a boundary-band row (overdetermined) ───
lab = m3full          # full grid; ROI membership additionally restricted to the valid z window
FATE = Dict(e => pcat_fat_erode(lab, e).mask for e in (0, 2, 4, 6))
inZ(c) = first(ZR) <= c[3] <= last(ZR)
function cell_voxels(g, k, mask)
    labs = Int[shell_label(g, k)]
    k <= K && append!(labs, [fat_label(k, i - 1) for (i, v) in enumerate(VESSELS) if VGROUP[v] == g])
    [c for c in CartesianIndices(lab) if Int(lab[c]) in labs && mask[c] && inZ(c)]
end

# calibration ROIs (erode-0 config): interior = erode-2 survivors, band = the rest of the cell
cal_rois = Vector{Vector{CartesianIndex{3}}}(); cal_cell = Int[]
for (i, (g, k)) in enumerate(CELLS)
    full = cell_voxels(g, k, trues(size(lab)))
    isempty(full) && continue
    int2 = [c for c in full if FATE[2][c]]
    band = [c for c in full if !FATE[2][c]]
    length(int2) >= 30 && (push!(cal_rois, int2); push!(cal_cell, i))
    length(band) >= 30 && (push!(cal_rois, band); push!(cal_cell, i))
end
mmean(roi, H) = mean(H[c] for c in roi)
m70cal = [mmean(r, H70F) for r in cal_rois]

# solve the fat cells from a W and measured means; non-fat known values on the RHS
function gtm_solve(W, m, t_nf)
    Wf = W[:, 1:40]; rhs = m .- W[:, 41:end] * t_nf
    # cells can be absent from every ROI (empty columns) — drop and refill with NaN
    keep = [j for j in 1:40 if sum(abs, view(Wf, :, j)) > 1e-8]
    t = fill(NaN, 40)
    t[keep] = qr(Wf[:, keep]) \ rhs
    (t = t, res = sqrt(mean(abs2, Wf[:, keep] * t[keep] .- rhs)))
end

function calibrate(rois, m)
    best = nothing
    for σxy in (0.35, 0.45, 0.55, 0.7, 0.85, 1.0), σz in (0.25, 0.4, 0.55, 0.7)
        W = build_W(rois, σxy, σz)
        s = gtm_solve(W, m, t_nf70)
        @printf("  σ_xy %.2f σ_z %.2f  residual %.3f HU\n", σxy, σz, s.res)
        (best === nothing || s.res < best.res) && (best = (σxy = σxy, σz = σz, res = s.res))
    end
    best
end
println("\nPSF calibration on the overdetermined erode-0 system ($(length(cal_rois)) ROIs, 40 unknowns):")
const BEST = calibrate(cal_rois, m70cal)
@printf("calibrated PSF: σ_xy = %.2f mm, σ_z = %.2f mm (residual %.3f HU)\n",
        BEST.σxy, BEST.σz, BEST.res)

# ── recover the cells at each erode rule, score against truth ─────────────────────────
truthHU = pcat_truth_hu(D, 70.0)
dec = pcat_decoder(MODEL)
decode_mean(h70, h150) = wlp_simplex(dec.raw(h70, h150)[2], dec.raw(h70, h150)[3])

results = Dict{Int, Any}()
for e in ERODES
    rois = Vector{Vector{CartesianIndex{3}}}(); who = Int[]
    for (i, (g, k)) in enumerate(CELLS)
        vs = cell_voxels(g, k, FATE[e])
        length(vs) >= 30 || continue
        push!(rois, vs); push!(who, i)
        # a second, deeper-eroded row per cell where it exists — keeps the system overdetermined
        e2 = e + 2
        if haskey(FATE, e2)
            vs2 = cell_voxels(g, k, FATE[e2])
            length(vs2) >= 30 && (push!(rois, vs2); push!(who, i))
        end
    end
    W = build_W(rois, BEST.σxy, BEST.σz)
    s70 = gtm_solve(W, [mmean(r, H70F) for r in rois], t_nf70)
    s150 = gtm_solve(W, [mmean(r, H150F) for r in rois], t_nf150)
    rows = NamedTuple[]
    for (i, (g, k)) in enumerate(CELLS)
        isnan(s70.t[i]) && continue
        t = D.gt[shell_label(g, k)]
        f = decode_mean(s70.t[i], s150.t[i])
        push!(rows, (g = g, k = k, tHU = truthHU[shell_label(g, k)], hu = s70.t[i],
                     hu150 = s150.t[i], t = t, f = f))
    end
    hurms = sqrt(mean([(r.hu - r.tHU)^2 for r in rows]))
    @printf("\n=== erode %d px: %d ROIs, %d/40 cells recovered; GTM residual %.2f HU ===\n",
            e, length(rois), length(rows), s70.res)
    @printf("  HU vs truth: rms %.2f HU, max |Δ| %.2f HU\n", hurms,
            maximum(abs(r.hu - r.tHU) for r in rows))
    @printf("  %-10s %8s %8s %8s\n", "GTM CCC", "water", "lipid", "protein")
    ccs = [ccc([r.t[i] for r in rows], [r.f[i] for r in rows]) for i in 1:3]
    @printf("  %-10s %8.4f %8.4f %8.4f\n", "", ccs...)
    for (nm, i) in (("water", 1), ("lipid", 2), ("protein", 3))
        rmse = sqrt(mean([(r.f[i] - r.t[i])^2 for r in rows]))
        bias = mean([r.f[i] - r.t[i] for r in rows])
        @printf("      %-8s RMSE %5.2f pp  bias %+5.2f pp\n", nm, 100rmse, 100bias)
    end
    results[e] = (rows = rows, ccs = ccs, hurms = hurms)
end

# ── figure: recovered HU profile vs truth + fraction scatter at each erode ────────────
COLG = Dict("healthy" => CM.RGBf(.20,.45,.80), "diseased" => CM.RGBf(.85,.20,.18))
fig = CM.Figure(size = (1620, 460 * length(ERODES)))
for (rowi, e) in enumerate(ERODES)
    rows = results[e].rows
    ax = CM.Axis(fig[rowi, 1]; title = "erode $e px — GTM-recovered HU vs truth",
        titlesize = 14, xlabel = rowi == length(ERODES) ? "shell (mm)" : "",
        ylabel = "HU at 70 keV", xticks = 1:2:20)
    for g in ("healthy", "diseased")
        rr = sort([r for r in rows if r.g == g]; by = r -> r.k)
        isempty(rr) && continue
        CM.lines!(ax, [Float64(r.k) for r in rr], [r.tHU for r in rr];
                  color = COLG[g], linewidth = 2, linestyle = :dash)
        CM.scatterlines!(ax, [Float64(r.k) for r in rr], [r.hu for r in rr];
                         color = COLG[g], linewidth = 2.4, markersize = 7)
    end
    for (col, (nm, i, c)) in enumerate((("water", 1, CM.RGBf(.23,.46,.69)),
                                        ("lipid", 2, CM.RGBf(.90,.60,.10)),
                                        ("protein", 3, CM.RGBf(.76,.27,.24))))
        g = [r.t[i] for r in rows]; m = [r.f[i] for r in rows]
        lo = min(minimum(g), minimum(m)); hi = max(maximum(g), maximum(m))
        pad = 0.08 * (hi - lo) + 1e-3; L = (100 * (lo - pad), 100 * (hi + pad))
        ax2 = CM.Axis(fig[rowi, col + 1]; title = "$nm  CCC $(round(results[e].ccs[i], digits=3))",
            titlesize = 13, aspect = CM.AxisAspect(1), limits = (L, L),
            xlabel = rowi == length(ERODES) ? "truth (%)" : "", ylabel = col == 1 ? "GTM (%)" : "")
        CM.lines!(ax2, [L[1], L[2]], [L[1], L[2]]; color = :gray55, linestyle = :dash)
        for grp in ("healthy", "diseased")
            sel = [j for j in eachindex(rows) if rows[j].g == grp]
            CM.scatter!(ax2, 100 .* g[sel], 100 .* m[sel]; color = (c, grp == "healthy" ? 0.95 : 0.5),
                marker = grp == "healthy" ? :circle : :utriangle, markersize = 10,
                strokewidth = 0.5, strokecolor = :white)
        end
    end
end
CM.Label(fig[0, :], "geometric transfer matrix on the HU pair (PSF σ_xy $(BEST.σxy), σ_z $(BEST.σz) mm, " *
    "calibrated on the overdetermined erode-0 system) → poly2 decode at the recovered means";
    fontsize = 15, font = :bold)
CM.save(joinpath(OUT, "pcat_profile_gtm.png"), fig; px_per_unit = 2)
println("\nfigure -> ", joinpath(OUT, "pcat_profile_gtm.png"))

open(joinpath(OUT, "pcat_profile_gtm.csv"), "w") do io
    println(io, "erode,group,shell_mm,truth_HU,gtm_HU70,gtm_HU150,gt_water,gt_lipid,gt_protein," *
                "gtm_water,gtm_lipid,gtm_protein")
    for e in ERODES, r in results[e].rows
        println(io, "$e,$(r.g),$(r.k),$(r.tHU),$(r.hu),$(r.hu150),$(r.t[1]),$(r.t[2]),$(r.t[3])," *
                    "$(r.f[1]),$(r.f[2]),$(r.f[3])")
    end
end
println("csv -> ", joinpath(OUT, "pcat_profile_gtm.csv"))
