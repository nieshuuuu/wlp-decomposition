# GTM v3 — measured kernel, measured tissue levels, smooth shell basis.
#
# v2's post-mortem: with exact fractional geometry the recovered diseased profile drifts
# monotonically to −46 HU at shell 20 and +10 HU at shell 1 — the signature of UNDERESTIMATED
# long-range spill in both directions — and the PSF calibration pinned at both grid edges
# (σ_xy 0.70 top, σ_z 0.30 bottom): the Gaussian/DoG SHAPE is wrong, not its width. Separately,
# the myocardium plateau reads 33.1 HU against a 43.8 HU theory value — the chain has a
# tissue-level bias, so putting THEORY values on the GTM right-hand side injects it into the fat.
#
# v3 measures everything it can measure and never touches the fat truth:
#   1. KERNEL: a nonparametric discrete kernel β on (in-plane-radius, |Δz|) bins, fitted by
#      linear least squares on voxels ≥ 6 mm from any fat, where the field is a known mixture of
#      measured tissue levels — this captures the FBP kernel's real tails and negative lobes.
#   2. TISSUE LEVELS: non-fat region values from DEEP-INTERIOR means (≥ 6 mm from any boundary),
#      not theory. Thin structures with no interior (wall, lumen) become two extra unknowns
#      solved alongside the fat cells.
#   3. SHELL BASIS: per-group hat basis on 10 knots — the smooth profile the phantom actually
#      contains — removing the 1 mm-shell collinearity Rousset warned about, with no λ to tune.
import CairoMakie as CM
import FFTW
using Statistics: mean, median
using LinearAlgebra: qr
using Printf: @printf
include(joinpath(@__DIR__, "pcat_common.jl"))

const D = pcat_load(get(ENV, "PCAT_ACQ", "pcat_acq_shell.jls"))
const MODEL = pcat_model()
const ERODES = [parse(Int, e) for e in split(get(ENV, "PCAT_PVC_ERODES", "0,2,4"), ",")]
const SS = 3
const KR_MM = 4.2                       # kernel in-plane reach (12 px); z reach ±2 slices
const KZ = 2

m3full = pcat_label_grid(D)
ZR, plateau = pcat_valid_z(D, m3full; trim = 1)
H70F = Float64.(D.hu_lo); H150F = Float64.(D.hu_hi)
lab = m3full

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
const NONFAT = pcat_nonfat_regions()
const NF = length(NONFAT)
const NR = 40 + NF
regid(l) = begin
    c = cell_of(l)
    c !== nothing && return cellidx[c]
    for (j, (_, sel, _)) in enumerate(NONFAT)
        sel(l) && return 40 + j
    end
    0
end
const WALL_R = 40 + findfirst(n -> n[1] == "wall", NONFAT)
const LUMEN_R = 40 + findfirst(n -> n[1] == "lumen", NONFAT)

# ── fractional occupancy (3x supersampled), sparse views ──────────────────────────────
@info "supersampled resample + box count..."
sup = pcat_label_grid_at(D, (SS * RECON_N, SS * RECON_N, SS * RECON_NZ))
FRAC = [zeros(UInt8, size(lab)) for _ in 1:NR]
let lut = [Int16(regid(l)) for l in 0:255]
    @inbounds for k in axes(sup, 3), j in axes(sup, 2), i in axes(sup, 1)
        r = lut[Int(sup[i, j, k]) + 1]
        r > 0 || continue
        FRAC[r][(i + SS - 1) ÷ SS, (j + SS - 1) ÷ SS, (k + SS - 1) ÷ SS] += 0x01
    end
end
sup = nothing; GC.gc()

# ── distances that gate the measurements ──────────────────────────────────────────────
# Shell-to-shell partitions are zero-contrast bins of the same tissue, so "interior" for the fat
# means far from NON-FAT occupancy; for a non-fat region it means far from any occupancy of a
# DIFFERENT material class (fat or another non-fat tissue).
fatmask = falses(size(lab))
nonfat_occ = falses(size(lab))                 # any non-fat fractional occupancy at all
@inbounds for c in CartesianIndices(lab)
    r = regid(Int(lab[c]))
    r in 1:40 && (fatmask[c] = true)
end
for j in 1:NF
    F = FRAC[40 + j]
    @inbounds for c in eachindex(F)
        F[c] != 0x00 && (nonfat_occ[c] = true)
    end
end
fat_occ = falses(size(lab))
for r in 1:40
    F = FRAC[r]
    @inbounds for c in eachindex(F)
        F[c] != 0x00 && (fat_occ[c] = true)
    end
end
DFAT = sqrt.(pcat_edt3sq(fat_occ, PX_MM, DZ_MM))        # distance to any fat occupancy
DNONFAT = sqrt.(pcat_edt3sq(nonfat_occ, PX_MM, DZ_MM))  # distance to any non-fat occupancy
inZ(c) = first(ZR) <= c[3] <= last(ZR)
# FDK-reliable cylinder: the recon is a zoomed 18 cm FOV and voxels near its rim are truncation
# garbage (body-wall "muscle" read −1929 HU) — every measurement stays within 70 mm of centre.
const CTR = (size(lab, 1) + 1) / 2
inFOV(c) = hypot((c[1] - CTR) * PX_MM, (c[2] - CTR) * PX_MM) < 70.0

# material-interface map: a recon voxel where ≥ 2 material classes have subvoxel occupancy
# (all 40 fat cells count as ONE class — shell partitions carry no contrast)
iface = falses(size(lab))
@inbounds for c in CartesianIndices(lab)
    n = fat_occ[c] ? 1 : 0
    for j in 1:NF
        FRAC[40 + j][c] != 0x00 && (n += 1)
        n >= 2 && break
    end
    n >= 2 && (iface[c] = true)
end
DIFACE = sqrt.(pcat_edt3sq(iface, PX_MM, DZ_MM))

# ── measured tissue levels: exact deep interior per region, inside the reliable FOV ───
t_meas70 = fill(NaN, NF); t_meas150 = fill(NaN, NF)
println("measured tissue levels (deep interior, valid z, central 70 mm):")
for j in 1:NF
    r = 40 + j
    own = FRAC[r] .== UInt8(SS^3)
    vs = CartesianIndex{3}[]
    if count(own) >= 1000
        dq = pcat_edt3sq(.!own, PX_MM, DZ_MM)          # distance to anything not fully-this-region
        vs = [c for c in CartesianIndices(lab) if own[c] && dq[c] > 36.0 && inZ(c) && inFOV(c)]
    end
    th70 = huof(NONFAT[j][3], 70.0)
    if length(vs) >= 200
        t_meas70[j] = mean(H70F[c] for c in vs); t_meas150[j] = mean(H150F[c] for c in vs)
        @printf("  %-10s n %7d   HU70 %8.2f (theory %8.2f)   HU150 %8.2f\n",
                NONFAT[j][1], length(vs), t_meas70[j], th70, t_meas150[j])
    else
        t_meas70[j] = th70; t_meas150[j] = huof(NONFAT[j][3], 150.0)
        @printf("  %-10s n %7d   -> theory %8.2f (no usable deep interior)\n",
                NONFAT[j][1], length(vs), th70)
    end
end

# ── kernel fit: discrete taps on (in-plane radius, |Δz|) bins, linear LS ─────────────
const REDGES = [0.0, 0.19, 0.37, 0.55, 0.73, 1.06, 1.42, 2.12, 2.83, KR_MM]
const NRB = length(REDGES) - 1
binof(rmm) = rmm >= KR_MM ? 0 : searchsortedlast(REDGES, rmm)
taps = [Tuple{Int,Int,Int}[] for _ in 1:NRB, _ in 0:KZ]
const RPX = ceil(Int, KR_MM / PX_MM)
for dk in -KZ:KZ, dj in -RPX:RPX, di in -RPX:RPX
    b = binof(hypot(di * PX_MM, dj * PX_MM))
    b == 0 && continue
    push!(taps[b, abs(dk) + 1], (di, dj, dk))
end
const NB = NRB * (KZ + 1)
tapsets = vec(taps)

# the known field the kernel acts on: measured tissue levels on the fractional geometry;
# fat filled at its own interior level (never used — fit voxels stay ≥ 6 mm from fat)
fat_ivox = [c for c in CartesianIndices(lab) if fatmask[c] && DNONFAT[c] > 2.0 && inZ(c) && inFOV(c)]
isempty(fat_ivox) && error("no interior fat voxels — gates are wrong")
fat_lvl70 = mean(H70F[c] for c in fat_ivox)
fat_lvl150 = mean(H150F[c] for c in fat_ivox)
T70 = zeros(size(lab)); T150 = zeros(size(lab))
for r in 1:NR
    F = FRAC[r]
    v70 = r <= 40 ? fat_lvl70 : t_meas70[r - 40]
    v150 = r <= 40 ? fat_lvl150 : t_meas150[r - 40]
    @inbounds for c in eachindex(F)
        F[c] != 0x00 && (T70[c] += v70 * F[c] / SS^3; T150[c] += v150 * F[c] / SS^3)
    end
end

fitvox = [c for c in CartesianIndices(lab)
          if DFAT[c] > 6.0 && inZ(c) && inFOV(c) && DIFACE[c] < 3.0 &&
             RPX < c[1] <= size(lab,1) - RPX && RPX < c[2] <= size(lab,2) - RPX &&
             KZ < c[3] <= size(lab,3) - KZ]
if length(fitvox) > 400_000                     # LS is overdetermined long before this
    import Random
    Random.seed!(20260808)
    fitvox = fitvox[Random.randperm(length(fitvox))[1:400_000]]
end
@printf("kernel fit voxels (≥6 mm from fat, <3 mm from a boundary): %d\n", length(fitvox))
Xk = zeros(length(fitvox), NB)
for (row, c) in enumerate(fitvox)
    for (b, ts) in enumerate(tapsets)
        s = 0.0
        @inbounds for (di, dj, dk) in ts
            s += T70[c[1] + di, c[2] + dj, c[3] + dk]
        end
        Xk[row, b] = s
    end
end
yk = [H70F[c] for c in fitvox]
# soft unit-DC constraint (CT preserves the mean): Σ_b β_b·|S_b| = 1, weighted strongly
dcrow = Float64[length(ts) for ts in tapsets]
Wdc = 1e4
XtX = Xk' * Xk .+ Wdc .* (dcrow * dcrow'); Xty = Xk' * yk .+ Wdc .* dcrow
β = XtX \ Xty
res_k = sqrt(mean(abs2, Xk * β .- yk))
@printf("kernel LS residual %.2f HU; DC gain %.4f\n", res_k, sum(β .* dcrow))
println("fitted kernel (per-tap weight × 1e3, rows = radius bins, cols = |Δz| 0,1,2):")
for rb in 1:NRB
    @printf("  r ∈ [%.2f, %.2f) mm  ", REDGES[rb], REDGES[rb+1])
    for dz in 0:KZ
        @printf("%9.3f", 1e3 * β[(dz * NRB) + rb])
    end
    println()
end

# ── W via FFT convolution with the fitted kernel ─────────────────────────────────────
Kern = zeros(size(lab))
mid = (1, 1, 1)
for (b, ts) in enumerate(tapsets), (di, dj, dk) in ts
    Kern[mod1(1 + di, size(lab,1)), mod1(1 + dj, size(lab,2)), mod1(1 + dk, size(lab,3))] = β[b]
end
Kern[1,1,1] = β[1]   # centre tap belongs to radius bin 1, dz 0 — set explicitly, not doubled
PK = FFTW.rfft(Kern)
conv_kern(A) = FFTW.irfft(FFTW.rfft(A) .* PK, size(A, 1))

FATE = Dict(e => pcat_fat_erode(lab, e).mask for e in (0, 2, 4, 6))
function cell_voxels(g, k, mask)
    labs = Int[shell_label(g, k)]
    k <= K && append!(labs, [fat_label(k, i - 1) for (i, v) in enumerate(VESSELS) if VGROUP[v] == g])
    [c for c in CartesianIndices(lab) if Int(lab[c]) in labs && mask[c] && inZ(c)]
end
const NZ = [(idx = Int32[], cnt = UInt8[]) for _ in 1:NR]
for r in 1:NR
    F = FRAC[r]
    for (li, v) in enumerate(F)
        v != 0x00 && (push!(NZ[r].idx, Int32(li)); push!(NZ[r].cnt, v))
    end
end
"W[i, r] over all regions via ⟨K∗1_ROI, frac_r⟩ — kernel is symmetric under flip by construction."
function build_W(rois)
    W = zeros(length(rois), NR)
    A = zeros(Float64, size(lab))
    for (i, roi) in enumerate(rois)
        fill!(A, 0.0)
        for c in roi; A[c] = 1.0; end
        B = conv_kern(A)
        @inbounds for r in 1:NR
            nz = NZ[r]; s = 0.0
            for q in eachindex(nz.idx)
                s += B[nz.idx[q]] * nz.cnt[q]
            end
            W[i, r] = s / (SS^3 * length(roi))
        end
    end
    W
end

# ── solve: fat cells on a smooth per-group hat basis + wall & lumen as free unknowns ──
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
Bg = [hatval(Float64(k), j) for k in 1:NSHELL, j in eachindex(KNOTS)]   # partition of unity
NBASE = length(KNOTS)
function solve3(W, m, t_nf)
    nroi = size(W, 1)
    # columns: healthy basis (NBASE) | diseased basis (NBASE) | wall | lumen
    Xs = zeros(nroi, 2NBASE + 2)
    rhs = copy(m)
    for j in 1:NF
        r = 40 + j
        (r == WALL_R || r == LUMEN_R) && continue
        rhs .-= W[:, r] .* t_nf[j]
    end
    for i in 1:nroi, j in 1:NBASE
        Xs[i, j]         = sum(W[i, cellidx[("healthy", k)]] * Bg[k, j] for k in 1:NSHELL)
        Xs[i, NBASE + j] = sum(W[i, cellidx[("diseased", k)]] * Bg[k, j] for k in 1:NSHELL)
    end
    Xs[:, 2NBASE + 1] = W[:, WALL_R]; Xs[:, 2NBASE + 2] = W[:, LUMEN_R]
    a = qr(Xs) \ rhs
    t = fill(NaN, 40)
    for k in 1:NSHELL
        t[cellidx[("healthy", k)]]  = sum(Bg[k, j] * a[j] for j in 1:NBASE)
        t[cellidx[("diseased", k)]] = sum(Bg[k, j] * a[NBASE + j] for j in 1:NBASE)
    end
    (t = t, wall = a[end-1], lumen = a[end], res = sqrt(mean(abs2, Xs * a .- rhs)))
end

truthHU = pcat_truth_hu(D, 70.0)
dec = pcat_decoder(MODEL)
decode_mean(h70, h150) = wlp_simplex(dec.raw(h70, h150)[2], dec.raw(h70, h150)[3])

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
    W = build_W(rois)
    s70 = solve3(W, [mean(H70F[c] for c in r) for r in rois], t_meas70)
    s150 = solve3(W, [mean(H150F[c] for c in r) for r in rois], t_meas150)
    rows = NamedTuple[]
    for (i, (g, k)) in enumerate(CELLS)
        isnan(s70.t[i]) && continue
        t = D.gt[shell_label(g, k)]
        push!(rows, (g = g, k = k, tHU = truthHU[shell_label(g, k)], hu = s70.t[i],
                     hu150 = s150.t[i], t = t, f = decode_mean(s70.t[i], s150.t[i])))
    end
    hurms = sqrt(mean([(r.hu - r.tHU)^2 for r in rows]))
    ccs = [ccc([r.t[i] for r in rows], [r.f[i] for r in rows]) for i in 1:3]
    @printf("\n=== erode %d px: %d ROIs; residual %.2f HU; wall %.1f lumen %.1f HU ===\n",
            e, length(rois), s70.res, s70.wall, s70.lumen)
    @printf("  HU vs truth: rms %.2f HU, max |Δ| %.2f HU\n", hurms,
            maximum(abs(r.hu - r.tHU) for r in rows))
    @printf("  GTM3 CCC  %8s %8s %8s\n", "water", "lipid", "protein")
    @printf("            %8.4f %8.4f %8.4f\n", ccs...)
    for (nm, i) in (("water", 1), ("lipid", 2), ("protein", 3))
        rmse = sqrt(mean([(r.f[i] - r.t[i])^2 for r in rows]))
        bias = mean([r.f[i] - r.t[i] for r in rows])
        @printf("      %-8s RMSE %5.2f pp  bias %+5.2f pp\n", nm, 100rmse, 100bias)
    end
    results[e] = (rows = rows, ccs = ccs, hurms = hurms)
end

open(joinpath(OUT, "pcat_profile_gtm3.csv"), "w") do io
    println(io, "erode,group,shell_mm,truth_HU,gtm_HU70,gtm_HU150,gt_water,gt_lipid,gt_protein," *
                "gtm_water,gtm_lipid,gtm_protein")
    for e in ERODES, r in results[e].rows
        println(io, "$e,$(r.g),$(r.k),$(r.tHU),$(r.hu),$(r.hu150),$(r.t[1]),$(r.t[2]),$(r.t[3])," *
                    "$(r.f[1]),$(r.f[2]),$(r.f[3])")
    end
end
println("csv -> ", joinpath(OUT, "pcat_profile_gtm3.csv"))
