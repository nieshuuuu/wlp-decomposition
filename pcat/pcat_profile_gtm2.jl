# GTM v2 — exact-geometry fractional regions + difference-of-Gaussians PSF.
#
# v1 (pcat_profile_gtm.jl) builds W from BINARY region indicators on the recon lattice: the
# nearest-neighbour label resample places every boundary with up to half-voxel error, which at the
# lung interface (~800 HU step) is tens of HU of structured model error — the same error that
# dominated the Fourier-feature fit's residual. v2 removes both known model errors:
#
#   1. GEOMETRY: the slab (0.5 mm) labels are resampled at 3x the recon lattice and box-counted
#      into per-region FRACTIONAL occupancy (UInt8 counts 0..27) — boundary placement to 0.12 mm.
#   2. PSF: difference-of-Gaussians (1+α)·G_σ − α·G_2σ — the FBP kernel's negative lobes, which a
#      single Gaussian cannot represent. W is LINEAR in the kernel, so W_eff = (1+α)W_σ − α W_2σ
#      and α costs nothing to calibrate; (σ_xy, σ_z, α) minimize the residual of the same
#      overdetermined interior+band system as v1 (fat truth never enters).
#
# Everything else follows v1: known non-fat HU on the right-hand side, decode-at-mean, CCC.
import CairoMakie as CM
using Statistics: mean
using LinearAlgebra: qr
using Printf: @printf
include(joinpath(@__DIR__, "pcat_common.jl"))

const D = pcat_load(get(ENV, "PCAT_ACQ", "pcat_acq_shell.jls"))
const MODEL = pcat_model()
const ERODES = [parse(Int, e) for e in split(get(ENV, "PCAT_PVC_ERODES", "0,2,4"), ",")]
const SS = 3                                   # supersampling factor per axis

m3full = pcat_label_grid(D)
ZR, plateau = pcat_valid_z(D, m3full; trim = 1)
H70F = Float64.(D.hu_lo); H150F = Float64.(D.hu_hi)
lab = m3full
@info "valid z $ZR; supersampling $(SS)x -> $(SS*RECON_N)^2 x $(SS*RECON_NZ)"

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
const NR = 40 + length(NONFAT)
regid(l) = begin
    c = cell_of(l)
    c !== nothing && return cellidx[c]
    for (j, (_, sel, _)) in enumerate(NONFAT)
        sel(l) && return 40 + j
    end
    0
end
t_nf70 = [huof(m, 70.0) for (_, _, m) in NONFAT]
t_nf150 = [huof(m, 150.0) for (_, _, m) in NONFAT]

# ── fractional occupancy per region, from the 3x supersampled label grid ──────────────
@info "supersampled resample + box count..."
sup = pcat_label_grid_at(D, (SS * RECON_N, SS * RECON_N, SS * RECON_NZ))
FRAC = [zeros(UInt8, size(lab)) for _ in 1:NR]             # counts 0..SS^3 (27)
let lut = [Int16(regid(l)) for l in 0:255]
    @inbounds for k in axes(sup, 3), j in axes(sup, 2), i in axes(sup, 1)
        r = lut[Int(sup[i, j, k]) + 1]
        r > 0 || continue
        FRAC[r][(i + SS - 1) ÷ SS, (j + SS - 1) ÷ SS, (k + SS - 1) ÷ SS] += 0x01
    end
end
sup = nothing; GC.gc()
# sparse view of the fractional counts: per region, the nonzero linear indices + counts.
# Boundary voxels belong to 2-4 regions, interior to 1, so the total nonzero count is ~1-2x the
# lattice — the per-ROI region pass drops from NR full sweeps to one sweep of the nonzeros.
const NZ = [(idx = Int32[], cnt = UInt8[]) for _ in 1:NR]
for r in 1:NR
    F = FRAC[r]
    for (li, v) in enumerate(F)
        v != 0x00 && (push!(NZ[r].idx, Int32(li)); push!(NZ[r].cnt, v))
    end
end
@info "fractional regions: $(sum(length(nz.idx) for nz in NZ)) nonzeros across $NR regions"

# ── W at a set of base Gaussian widths; DoG combined algebraically ────────────────────
# ⟨1_ROI, G∗frac_r⟩ = ⟨G∗1_ROI, frac_r⟩ — blur the ROI indicator once per (ROI, σ), then one
# sparse pass per region against the UNBLURRED fractional counts.
function build_Wbase(rois, σxy, σz)
    W = zeros(length(rois), NR)
    A = zeros(Float64, size(lab))
    for (i, roi) in enumerate(rois)
        fill!(A, 0.0)
        for c in roi; A[c] = 1.0; end
        B = pcat_blur3(A, σxy, σz)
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
FATE = Dict(e => pcat_fat_erode(lab, e).mask for e in (0, 2, 4, 6))
inZ(c) = first(ZR) <= c[3] <= last(ZR)
function cell_voxels(g, k, mask)
    labs = Int[shell_label(g, k)]
    k <= K && append!(labs, [fat_label(k, i - 1) for (i, v) in enumerate(VESSELS) if VGROUP[v] == g])
    [c for c in CartesianIndices(lab) if Int(lab[c]) in labs && mask[c] && inZ(c)]
end

cal_rois = Vector{Vector{CartesianIndex{3}}}()
for (g, k) in CELLS
    full = cell_voxels(g, k, trues(size(lab)))
    isempty(full) && continue
    int2 = [c for c in full if FATE[2][c]]; band = [c for c in full if !FATE[2][c]]
    length(int2) >= 30 && push!(cal_rois, int2)
    length(band) >= 30 && push!(cal_rois, band)
end
mmean(roi, H) = mean(H[c] for c in roi)
m70cal = [mmean(r, H70F) for r in cal_rois]

function gtm_solve(W, m, t_nf)
    Wf = W[:, 1:40]; rhs = m .- W[:, 41:end] * t_nf
    keep = [j for j in 1:40 if sum(abs, view(Wf, :, j)) > 1e-8]
    t = fill(NaN, 40)
    t[keep] = qr(Wf[:, keep]) \ rhs
    (t = t, res = sqrt(mean(abs2, Wf[:, keep] * t[keep] .- rhs)))
end

# base widths: each σ needs its 2σ partner present for the DoG combination
const σXYS = (0.35, 0.45, 0.55, 0.7)
const σZS = (0.3, 0.5)
const ALPHAS = (0.0, 0.1, 0.2, 0.35)
@info "building base W at $(length(σXYS)*length(σZS)) x 2 kernels..."
Wbase = Dict{Tuple{Float64,Float64,Int},Matrix{Float64}}()
for σxy in σXYS, σz in σZS
    Wbase[(σxy, σz, 1)] = build_Wbase(cal_rois, σxy, σz)
    Wbase[(σxy, σz, 2)] = build_Wbase(cal_rois, 2σxy, 2σz)
end
best = let b = nothing
    for σxy in σXYS, σz in σZS, α in ALPHAS
        W = (1 + α) .* Wbase[(σxy, σz, 1)] .- α .* Wbase[(σxy, σz, 2)]
        s = gtm_solve(W, m70cal, t_nf70)
        @printf("  σ_xy %.2f σ_z %.2f α %.2f  residual %.3f HU\n", σxy, σz, α, s.res)
        (b === nothing || s.res < b.res) && (b = (σxy = σxy, σz = σz, α = α, res = s.res))
    end
    b
end
@printf("calibrated PSF: σ_xy %.2f mm, σ_z %.2f mm, DoG α %.2f (residual %.3f HU)\n",
        best.σxy, best.σz, best.α, best.res)

# ── recover, score ────────────────────────────────────────────────────────────────────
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
    W = (1 + best.α) .* build_Wbase(rois, best.σxy, best.σz) .-
        best.α .* build_Wbase(rois, 2best.σxy, 2best.σz)
    s70 = gtm_solve(W, [mmean(r, H70F) for r in rois], t_nf70)
    s150 = gtm_solve(W, [mmean(r, H150F) for r in rois], t_nf150)
    rows = NamedTuple[]
    for (i, (g, k)) in enumerate(CELLS)
        isnan(s70.t[i]) && continue
        t = D.gt[shell_label(g, k)]
        push!(rows, (g = g, k = k, tHU = truthHU[shell_label(g, k)], hu = s70.t[i],
                     hu150 = s150.t[i], t = t, f = decode_mean(s70.t[i], s150.t[i])))
    end
    hurms = sqrt(mean([(r.hu - r.tHU)^2 for r in rows]))
    ccs = [ccc([r.t[i] for r in rows], [r.f[i] for r in rows]) for i in 1:3]
    @printf("\n=== erode %d px: %d ROIs, %d/40 cells; GTM residual %.2f HU ===\n",
            e, length(rois), length(rows), s70.res)
    @printf("  HU vs truth: rms %.2f HU, max |Δ| %.2f HU\n", hurms,
            maximum(abs(r.hu - r.tHU) for r in rows))
    @printf("  GTM2 CCC  %8s %8s %8s\n", "water", "lipid", "protein")
    @printf("            %8.4f %8.4f %8.4f\n", ccs...)
    for (nm, i) in (("water", 1), ("lipid", 2), ("protein", 3))
        rmse = sqrt(mean([(r.f[i] - r.t[i])^2 for r in rows]))
        bias = mean([r.f[i] - r.t[i] for r in rows])
        @printf("      %-8s RMSE %5.2f pp  bias %+5.2f pp\n", nm, 100rmse, 100bias)
    end
    results[e] = (rows = rows, ccs = ccs, hurms = hurms)
end

open(joinpath(OUT, "pcat_profile_gtm2.csv"), "w") do io
    println(io, "erode,group,shell_mm,truth_HU,gtm_HU70,gtm_HU150,gt_water,gt_lipid,gt_protein," *
                "gtm_water,gtm_lipid,gtm_protein")
    for e in ERODES, r in results[e].rows
        println(io, "$e,$(r.g),$(r.k),$(r.tHU),$(r.hu),$(r.hu150),$(r.t[1]),$(r.t[2]),$(r.t[3])," *
                    "$(r.f[1]),$(r.f[2]),$(r.f[3])")
    end
end
println("csv -> ", joinpath(OUT, "pcat_profile_gtm2.csv"))
