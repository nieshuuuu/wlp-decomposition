# Radial profile by regression on CONTINUOUS distance, with typed partial-volume covariates —
# the shell-mean replacement (docs/continuous_penalty_design.md §8.3, extended for PVE).
#
# The measured shell means fail in a specific, physical way: voxels near the vessel wall are
# blur-mixed with +43..+56 HU tissue (shells 1-2 read ~20 HU high), voxels near the lung margin
# are mixed with -741 HU lung (outer diseased shells read ~8 HU low). Erosion throws those voxels
# away; this script MODELS the contamination instead and reads off the clean profile:
#
#     HU_v = g(d_v) + c_pos * q(b_pos,v) + c_neg * q(b_neg,v) + noise
#
#   g       smooth radial law — hat basis on 0.5 mm knots + second-difference penalty
#           (a degree-1 P-spline: null space = linear ramps, the truth's local class)
#   q(b)    = 0.5 * erfc(b / (sqrt(2) * sigma)), the PSF mass beyond a planar boundary at
#           distance b — sigma = 1.0 mm is the measured point spread (pcat_deconv_design.jl),
#           NOT a free parameter; c_pos, c_neg (per group, per energy) are the only nuisance
#           amplitudes and carry the two boundary types' opposite signs
#   b_pos   3D anisotropic chamfer distance to non-fat tissue with positive HU (wall, muscle,
#           blood, soft tissue, myocardium...); b_neg = same to lung/air. 3D because the 1 mm
#           slices make the z-neighbours a real contamination path even though the radial
#           coordinate itself stays in-plane (same convention as pcat_radial_profile.jl).
#
# Fractions are decoded AT THE MEAN (poly2 on the cleaned HU pair per cell) — the DECT reporting
# convention, which also removes the noise-induced Jensen bias of averaging voxel-wise decodes.
#
# Reported side by side, never mixed: clinical-gated shell mean (the FAI construct, unchanged),
# plain local-linear regression on d (no PVE term — shows why the covariates are needed), and the
# PVE-corrected profile. Erode rule e in {0, 2, 4} selects which voxels FIT the regression.
import CairoMakie as CM
using Statistics: mean, std
using Printf: @printf
include(joinpath(@__DIR__, "pcat_common.jl"))

const D = pcat_load(get(ENV, "PCAT_ACQ", "pcat_acq_shell.jls"))
const MODEL = pcat_model()
const ERODES = [parse(Int, e) for e in split(get(ENV, "PCAT_PVC_ERODES", "0,2,4"), ",")]
const SIGMA_PSF = 1.0                 # mm, measured — see pcat_deconv_design.jl
const LAMS = 3.0e3                    # D2 penalty on the hat coefficients (sensitivity-checked)

# Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7) — avoids a SpecialFunctions dependency
function erfc_as(x)
    x < 0 && return 2 - erfc_as(-x)
    t = 1 / (1 + 0.3275911x)
    t * @evalpoly(t, 0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429) * exp(-x^2)
end
q_psf(b) = 0.5 * erfc_as(b / (sqrt(2) * SIGMA_PSF))

# ── grids, distances ──────────────────────────────────────────────────────────────────
m3 = pcat_label_grid(D)
ZR, plateau = pcat_valid_z(D, m3; trim = 1)
lab = m3[:,:,ZR]; H70 = Float64.(D.hu_lo[:,:,ZR]); H150 = Float64.(D.hu_hi[:,:,ZR])
nz = size(lab, 3)
@info "valid z $ZR (plateau $(round(plateau, digits=1)) HU)"

isfat(l)  = (40 <= l <= 75) || (88 <= l <= 127)            # shelled fat only (has gt + distance)
isneg(l)  = l == 0 || l == 6                               # air, lung
ispos(l)  = !isfat(l) && !isneg(l) && l != 29              # label 29 = unshelled pericardial fat:
                                                           # fat, so not a contaminant — neither set

# EXACT anisotropic Euclidean distance transform (Felzenszwalb-Huttenlocher, separable parabolic
# passes). The metric matters: the shells were carved by scipy's exact 3-D Euclidean EDT
# (add_distance_shells.py: `distance_transform_edt(~coron, sampling=0.5mm)`, shell k =
# dist ∈ (k−1, k]), and a city-block chamfer overestimates diagonals by up to 41 % — measured as
# only 38 % shell-label agreement. This reproduces the carve's metric on the recon lattice
# (0.352 mm in-plane, 1 mm slices), the only approximation being the nearest-neighbour resample.
function dt1d!(d::Vector{Float64}, f::Vector{Float64}, v::Vector{Int}, z::Vector{Float64}, w::Float64)
    n = length(f); w2 = w * w
    k = 1; v[1] = 1; z[1] = -1e30; z[2] = 1e30
    @inbounds for q in 2:n
        s = 0.0
        while true
            p = v[k]
            s = ((f[q] + w2*q^2) - (f[p] + w2*p^2)) / (2w2 * (q - p))
            s > z[k] && break
            k -= 1
        end
        k += 1; v[k] = q; z[k] = s; z[k+1] = 1e30
    end
    k = 1
    @inbounds for q in 1:n
        while z[k+1] < q; k += 1; end
        p = v[k]
        d[q] = w2 * (q - p)^2 + f[p]
    end
    d
end
"Squared exact Euclidean distance to `mask`, spacings (wx, wx, wz) in mm."
function edt3sq(mask::BitArray{3}, wx, wz)
    n1, n2, n3 = size(mask)
    D = Array{Float64}(undef, n1, n2, n3)
    @inbounds for i in eachindex(mask); D[i] = mask[i] ? 0.0 : 1e12; end
    nmax = max(n1, n2, n3)
    f = Vector{Float64}(undef, nmax); d = Vector{Float64}(undef, nmax)
    v = Vector{Int}(undef, nmax); z = Vector{Float64}(undef, nmax + 1)
    for k in 1:n3, j in 1:n2
        @views f[1:n1] .= D[:, j, k]; dt1d!(d, f, v, z, wx); @views D[:, j, k] .= d[1:n1]
    end
    for k in 1:n3, i in 1:n1
        @views f[1:n2] .= D[i, :, k]; dt1d!(d, f, v, z, wx); @views D[i, :, k] .= d[1:n2]
    end
    for j in 1:n2, i in 1:n1
        @views f[1:n3] .= D[i, j, :]; dt1d!(d, f, v, z, wz); @views D[i, j, :] .= d[1:n3]
    end
    D
end
BPOS = sqrt.(edt3sq(BitArray(ispos.(Int.(lab))), PX_MM, DZ_MM))
BNEG = sqrt.(edt3sq(BitArray(isneg.(Int.(lab))), PX_MM, DZ_MM))

# continuous d exactly as the carve defined it: 3-D Euclidean distance to the union of ALL
# coronary walls+lumens (labels 76-87); the group is already encoded in the shell label (the
# carve assigned it from the NEAREST coronary), so no per-group distance is needed.
coron = BitArray([76 <= Int(l) <= 87 for l in lab])
DALL = sqrt.(edt3sq(coron, PX_MM, DZ_MM))

# shell membership from the label (the reporting cells; truth lives here)
function cell_of(l)
    88 <= l <= 107 && return ("healthy", l - 87)
    108 <= l <= 127 && return ("diseased", l - 107)
    if 40 <= l <= 75
        k = K - div(l - 40, 6); i = mod(l - 40, 6) + 1
        return (VGROUP[VESSELS[i]], k)
    end
    nothing
end

# ── voxel table ───────────────────────────────────────────────────────────────────────
vox = NamedTuple[]
for c in CartesianIndices(lab)
    l = Int(lab[c]); isfat(l) || continue
    cell = cell_of(l); cell === nothing && continue
    g = cell[1]
    d = DALL[c]; d > 25.0 && continue
    push!(vox, (g = g, k = cell[2], d = d, qp = q_psf(BPOS[c]), qn = q_psf(BNEG[c]),
                h70 = H70[c], h150 = H150[c], c = c))
end
consist = mean(abs(clamp(ceil(Int, v.d), 1, 20) - v.k) <= 1 for v in vox)
@printf("fat voxels %d; continuous-d vs shell-label consistency (|Δbin| <= 1): %.1f %%\n",
        length(vox), 100consist)

# ── fit machinery ─────────────────────────────────────────────────────────────────────
const KNOTS = collect(0.25:0.5:20.75)               # hat centres; covers every shell
const NK = length(KNOTS)
hat(d, j) = max(0.0, 1.0 - abs(d - KNOTS[j]) / 0.5)
function hatrow!(row, d)
    fill!(row, 0.0)
    j = clamp(searchsortedlast(KNOTS, d), 1, NK)
    for jj in max(1, j-1):min(NK, j+2)
        row[jj] = hat(d, jj)
    end
    row
end

"Penalized WLS of y on [hat(d) | q(b_pos) | q(b_neg)]. `pvc=false` drops the covariates (plain
penalized local-linear-spline on d). Returns coefficient vector and the two amplitudes."
function fit_profile(vs, ykey; pvc = true)
    np = NK + (pvc ? 2 : 0)
    XtX = zeros(np, np); Xty = zeros(np); row = zeros(np); hrow = zeros(NK)
    for v in vs
        hatrow!(hrow, v.d)
        row[1:NK] = hrow
        pvc && (row[NK+1] = v.qp; row[NK+2] = v.qn)
        y = getfield(v, ykey)
        for a in 1:np
            row[a] == 0.0 && continue
            Xty[a] += row[a] * y
            for b in a:np
                row[b] == 0.0 && continue
                XtX[a, b] += row[a] * row[b]
            end
        end
    end
    for a in 2:np, b in 1:a-1; XtX[a, b] = XtX[b, a]; end
    # second-difference penalty on the hat coefficients only; ridge floor keeps empty knots finite
    for j in 2:NK-1
        for (a, ca) in ((j-1, 1.0), (j, -2.0), (j+1, 1.0)), (b, cb) in ((j-1, 1.0), (j, -2.0), (j+1, 1.0))
            XtX[a, b] += LAMS * ca * cb
        end
    end
    for j in 1:NK; XtX[j, j] += 1e-6; end
    β = XtX \ Xty
    (β = β, cpos = pvc ? β[NK+1] : 0.0, cneg = pvc ? β[NK+2] : 0.0)
end
geval(fit, d) = (hrow = zeros(NK); hatrow!(hrow, d); sum(hrow .* fit.β[1:NK]))

# ── decode-at-mean through poly2 (the DECT reporting convention) ──────────────────────
dec = pcat_decoder(MODEL)
decode_mean(h70, h150) = wlp_simplex(dec.raw(h70, h150)[2], dec.raw(h70, h150)[3])

truthHU = pcat_truth_hu(D, 70.0)
cells = [(g, k) for g in ("healthy", "diseased") for k in 1:NSHELL]
cell_label(g, k) = shell_label(g, k)

results = Dict{Int, Any}()
for e in ERODES
    FATE = pcat_fat_erode(lab, e).mask
    use = [v for v in vox if FATE[v.c]]
    # per-cell voxel lists come from the SAME erode rule; a cell reports if >= 30 voxels remain
    byc = Dict{Tuple{String,Int}, Vector{eltype(vox)}}()
    for v in use; push!(get!(byc, (v.g, v.k), eltype(vox)[]), v); end
    @printf("\n=== erode %d px (%.2f mm): %d voxels, %d/%d cells with n >= 30 ===\n",
            e, e*PX_MM, length(use), count(kv -> length(kv[2]) >= 30, byc), length(cells))
    fits = Dict((g, ykey, pvc) => fit_profile([v for v in use if v.g == g], ykey; pvc)
                for g in ("healthy", "diseased"), ykey in (:h70, :h150), pvc in (true, false))
    for g in ("healthy", "diseased")
        @printf("  %-9s PVE amplitudes (70 keV): c_pos = %+7.1f HU, c_neg = %+7.1f HU\n",
                g, fits[(g, :h70, true)].cpos, fits[(g, :h70, true)].cneg)
    end
    rows = NamedTuple[]
    for (g, k) in cells
        vs = get(byc, (g, k), eltype(vox)[])
        length(vs) >= 30 || continue
        t = D.gt[cell_label(g, k)]
        # clean HU per cell = mean of g(d_v) over the cell's voxels (b-contributions removed);
        # the plain-LLR column keeps the same definition without the covariates
        h70p  = mean(geval(fits[(g, :h70, true)],  v.d) for v in vs)
        h150p = mean(geval(fits[(g, :h150, true)], v.d) for v in vs)
        h70l  = mean(geval(fits[(g, :h70, false)],  v.d) for v in vs)
        h150l = mean(geval(fits[(g, :h150, false)], v.d) for v in vs)
        gate  = [v.h70 for v in vs if ADIPOSE_LO <= v.h70 <= ADIPOSE_HI]
        fpvc = decode_mean(h70p, h150p); fllr = decode_mean(h70l, h150l)
        push!(rows, (g = g, k = k, n = length(vs), tHU = truthHU[cell_label(g, k)],
                     gate = isempty(gate) ? NaN : mean(gate), llr = h70l, pvc = h70p,
                     t = t, fllr = fllr, fpvc = fpvc))
    end
    hu_err(f) = sqrt(mean([(f(r) - r.tHU)^2 for r in rows]))
    @printf("  HU vs truth over %d cells:  gated rms %.2f | LLR rms %.2f | PVC rms %.2f HU\n",
            length(rows), sqrt(mean([(r.gate - r.tHU)^2 for r in rows if !isnan(r.gate)])),
            hu_err(r -> r.llr), hu_err(r -> r.pvc))
    @printf("  %-28s %10s %10s %10s\n", "CCC (decode-at-mean)", "water", "lipid", "protein")
    for (nm, key) in (("plain LLR on d", :fllr), ("PVC (typed covariates)", :fpvc))
        cw = ccc([r.t[1] for r in rows], [getfield(r, key)[1] for r in rows])
        cl = ccc([r.t[2] for r in rows], [getfield(r, key)[2] for r in rows])
        cp = ccc([r.t[3] for r in rows], [getfield(r, key)[3] for r in rows])
        @printf("  %-28s %10.4f %10.4f %10.4f\n", nm, cw, cl, cp)
        for (mat, i) in (("water", 1), ("lipid", 2), ("protein", 3))
            rmse = sqrt(mean([(getfield(r, key)[i] - r.t[i])^2 for r in rows]))
            bias = mean([getfield(r, key)[i] - r.t[i] for r in rows])
            key == :fpvc && @printf("      %-8s RMSE %5.2f pp  bias %+5.2f pp\n", mat, 100rmse, 100bias)
        end
    end
    results[e] = rows
end

# ── figure: the image-1 panel with the corrected curves, PVC at each erode ────────────
fig = CM.Figure(size = (1560, 520 * length(ERODES)))
COLG = Dict("healthy" => CM.RGBf(.20,.45,.80), "diseased" => CM.RGBf(.85,.20,.18))
for (rowi, e) in enumerate(ERODES)
    rows = results[e]
    ax = CM.Axis(fig[rowi, 1]; title = "erode $e px — clinical gate vs LLR vs PVE-corrected",
        titlesize = 15, xlabel = rowi == length(ERODES) ? "shell (mm from the coronary)" : "",
        ylabel = "HU at 70 keV", xticks = 1:2:20)
    for g in ("healthy", "diseased")
        rr = sort([r for r in rows if r.g == g]; by = r -> r.k)
        isempty(rr) && continue
        sh = [Float64(r.k) for r in rr]
        CM.lines!(ax, sh, [r.tHU for r in rr]; color = COLG[g], linewidth = 2, linestyle = :dash)
        CM.scatterlines!(ax, sh, [r.gate for r in rr]; color = (COLG[g], 0.35), linewidth = 1.6,
                         markersize = 5)
        CM.scatterlines!(ax, sh, [r.llr for r in rr]; color = (COLG[g], 0.7), linewidth = 1.8,
                         markersize = 5, linestyle = :dot)
        CM.scatterlines!(ax, sh, [r.pvc for r in rr]; color = COLG[g], linewidth = 2.6,
                         markersize = 7)
    end
    if rowi == 1
        CM.Legend(fig[1, 1],
            [[CM.LineElement(color = COLG["healthy"], linewidth = 3),
              CM.LineElement(color = COLG["diseased"], linewidth = 3)],
             [CM.LineElement(color = :gray25, linewidth = 2, linestyle = :dash),
              CM.LineElement(color = (:gray25, 0.35), linewidth = 1.6),
              CM.LineElement(color = (:gray25, 0.7), linewidth = 1.8, linestyle = :dot),
              CM.LineElement(color = :gray25, linewidth = 2.6)]],
            [["healthy", "diseased"],
             ["truth", "clinical gate ([-190,-30])", "local-linear on d", "PVE-corrected"]],
            ["colour = group", "line = estimator"];
            tellwidth = false, tellheight = false, halign = :right, valign = :top,
            margin = (8,8,8,8), framevisible = false, labelsize = 10, titlesize = 10,
            titlefont = :bold, patchsize = (26, 11), groupgap = 12, rowgap = 1)
    end
end
CM.Label(fig[0, :], "radial HU profile by regression on continuous d — " *
    "HU_v = g(d) + c_pos·q(b_pos) + c_neg·q(b_neg), q = PSF mass beyond the boundary " *
    "(σ = $(SIGMA_PSF) mm, measured); fractions decoded at the cleaned mean";
    fontsize = 15, font = :bold)
CM.save(joinpath(OUT, "pcat_profile_pvc.png"), fig; px_per_unit = 2)
println("\nfigure -> ", joinpath(OUT, "pcat_profile_pvc.png"))

open(joinpath(OUT, "pcat_profile_pvc.csv"), "w") do io
    println(io, "erode,group,shell_mm,n,truth_HU,gated_HU,llr_HU,pvc_HU," *
                "gt_water,gt_lipid,gt_protein,pvc_water,pvc_lipid,pvc_protein," *
                "llr_water,llr_lipid,llr_protein")
    for e in ERODES, r in results[e]
        println(io, "$e,$(r.g),$(r.k),$(r.n),$(r.tHU),$(r.gate),$(r.llr),$(r.pvc)," *
                    "$(r.t[1]),$(r.t[2]),$(r.t[3]),$(r.fpvc[1]),$(r.fpvc[2]),$(r.fpvc[3])," *
                    "$(r.fllr[1]),$(r.fllr[2]),$(r.fllr[3])")
    end
end
println("csv -> ", joinpath(OUT, "pcat_profile_pvc.csv"))
