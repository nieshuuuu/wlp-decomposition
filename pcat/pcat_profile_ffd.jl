# Fourier-feature deconvolution of the HU field — the 2020s coordinate-network estimator, in its
# closed-form linear-head instantiation (no framework, no training corpus, deterministic).
#
# Lineage (2018+ survey, verified): Tancik et al., NeurIPS 2020 — Fourier features give a
# coordinate network a tunable stationary-kernel prior; Shen et al., NeRP, IEEE TNNLS 2022 —
# embed a prior image, then re-fit THROUGH the physics operator. Here both steps collapse into
# one linear solve, because the physics operator is a known Gaussian PSF and a Gaussian blur is
# DIAGONAL on Fourier features:
#
#     G_σ ∗ cos(ω·x + ψ) = exp(−(σ_xy²(ω_x²+ω_y²) + σ_z²ω_z²)/2) · cos(ω·x + ψ)
#
# Model:  measured ≈ G∗K + Σ_j w_j a_j φ_j,   clean field  u = K + Σ_j w_j φ_j
#   K   = NeRP-style prior image: non-fat labels at their theoretical HU, fat at a flat
#         data-derived level (median over the erode-8 interior — no ground truth touched)
#   φ_j = √2 cos(ω_j·x + ψ_j), ω_j ~ N(0, 1/ℓ²) per axis (mm), ψ_j ~ U(0, 2π), fixed seed
#   a_j = the analytic blur attenuation above — evaluating u with the UNattenuated φ is the
#         deconvolution; ℓ (spectral prior) and the ridge η control the inversion's conditioning
# (ℓ, η) are picked by held-out-voxel predictive error — truth never enters the fit.
import CairoMakie as CM
import Random
using Statistics: mean, median
using LinearAlgebra: Symmetric, mul!, BLAS, I
using Printf: @printf
include(joinpath(@__DIR__, "pcat_common.jl"))

const D = pcat_load(get(ENV, "PCAT_ACQ", "pcat_acq_shell.jls"))
const MODEL = pcat_model()
const ERODES = [parse(Int, e) for e in split(get(ENV, "PCAT_PVC_ERODES", "0,2,4"), ",")]
const σXY = parse(Float64, get(ENV, "PCAT_PSF_SIGMA_XY", "0.45"))
const σZ  = parse(Float64, get(ENV, "PCAT_PSF_SIGMA_Z", "0.40"))
const NFEAT = parse(Int, get(ENV, "PCAT_FFD_NFEAT", "4000"))
const SEED = 20260808

m3full = pcat_label_grid(D)
ZR, plateau = pcat_valid_z(D, m3full; trim = 1)
H70F = Float64.(D.hu_lo); H150F = Float64.(D.hu_hi)
lab = m3full
@info "valid z $ZR; PSF ($σXY, $σZ) mm; $NFEAT features"

function cell_of(l)
    88 <= l <= 107 && return ("healthy", l - 87)
    108 <= l <= 127 && return ("diseased", l - 107)
    if 40 <= l <= 75
        k = K - div(l - 40, 6); i = mod(l - 40, 6) + 1
        return (VGROUP[VESSELS[i]], k)
    end
    nothing
end
isfat(l) = (40 <= l <= 75) || (88 <= l <= 127)

# ── the prior image K, and its blur ───────────────────────────────────────────────────
FATE8 = pcat_fat_erode(lab, 8).mask
fat_lvl70 = median([H70F[c] for c in CartesianIndices(lab) if isfat(Int(lab[c])) && FATE8[c]])
fat_lvl150 = median([H150F[c] for c in CartesianIndices(lab) if isfat(Int(lab[c])) && FATE8[c]])
@printf("prior fat level: %.1f / %.1f HU (median over the erode-8 interior)\n", fat_lvl70, fat_lvl150)
K70 = Array{Float64}(undef, size(lab)); K150 = similar(K70)
let nf = pcat_nonfat_regions(), hu70 = Dict{Int,Float64}(), hu150 = Dict{Int,Float64}()
    for l in 0:130
        m = nothing
        for (_, sel, mat) in nf
            sel(l) && (m = mat; break)
        end
        hu70[l] = m === nothing ? fat_lvl70 : huof(m, 70.0)
        hu150[l] = m === nothing ? fat_lvl150 : huof(m, 150.0)
    end
    for c in CartesianIndices(lab)
        K70[c] = hu70[Int(lab[c])]; K150[c] = hu150[Int(lab[c])]
    end
end
GK70 = pcat_blur3(K70, σXY, σZ); GK150 = pcat_blur3(K150, σXY, σZ)

# ── fit rows: fat + a 3 mm halo, inside the valid z window; 5 % held out ─────────────
fatmask = BitArray(isfat.(Int.(lab)))
halo = pcat_blur3(Float64.(fatmask), 1.5, 1.0) .> 1e-3     # cheap 3σ-reach dilation
rows = CartesianIndex{3}[]
for c in CartesianIndices(lab)
    (first(ZR) <= c[3] <= last(ZR) && halo[c]) && push!(rows, c)
end
Random.seed!(SEED)
hold = falses(length(rows)); hold[Random.randperm(length(rows))[1:length(rows)÷20]] .= true
@printf("fit rows: %d (%d held out)\n", length(rows), count(hold))
X = Array{Float64}(undef, length(rows), 3)
for (i, c) in enumerate(rows)
    X[i, 1] = (c[1] - 1) * PX_MM; X[i, 2] = (c[2] - 1) * PX_MM; X[i, 3] = (c[3] - 1) * DZ_MM
end
R70 = [H70F[c] - GK70[c] for c in rows]; R150 = [H150F[c] - GK150[c] for c in rows]

# ── feature machinery: blocked normal equations on the ATTENUATED features ────────────
function features(ℓ)
    Random.seed!(SEED + 1)
    Ω = randn(NFEAT, 3) ./ ℓ
    ψ = 2π .* rand(NFEAT)
    a = [exp(-0.5 * (σXY^2 * (Ω[j,1]^2 + Ω[j,2]^2) + σZ^2 * Ω[j,3]^2)) for j in 1:NFEAT]
    (Ω = Ω, ψ = ψ, a = a)
end
function accumulate(ft, sel)
    idx = findall(sel)
    XtX = zeros(NFEAT, NFEAT); Xty70 = zeros(NFEAT); Xty150 = zeros(NFEAT)
    blk = 8_000
    Φ = Array{Float64}(undef, blk, NFEAT); P = Array{Float64}(undef, blk, NFEAT)
    for lo in 1:blk:length(idx)
        hi = min(lo + blk - 1, length(idx)); nb = hi - lo + 1
        ii = idx[lo:hi]
        mul!(view(P, 1:nb, :), X[ii, :], transpose(ft.Ω))
        @views P[1:nb, :] .+= ft.ψ'
        @views Φ[1:nb, :] .= sqrt(2) .* cos.(P[1:nb, :]) .* ft.a'
        Φv = view(Φ, 1:nb, :)
        mul!(XtX, transpose(Φv), Φv, 1.0, 1.0)
        mul!(Xty70, transpose(Φv), view(R70, ii), 1.0, 1.0)
        mul!(Xty150, transpose(Φv), view(R150, ii), 1.0, 1.0)
    end
    (XtX = XtX, Xty70 = Xty70, Xty150 = Xty150)
end
function predict(ft, w, cs; atten = true)                  # atten=false ⇒ the clean (deconvolved) field
    out = zeros(length(cs))
    blk = 8_000
    Xe = Array{Float64}(undef, blk, 3); P = Array{Float64}(undef, blk, NFEAT)
    for lo in 1:blk:length(cs)
        hi = min(lo + blk - 1, length(cs)); nb = hi - lo + 1
        for (r, c) in enumerate(cs[lo:hi])
            Xe[r,1] = (c[1]-1) * PX_MM; Xe[r,2] = (c[2]-1) * PX_MM; Xe[r,3] = (c[3]-1) * DZ_MM
        end
        mul!(view(P, 1:nb, :), view(Xe, 1:nb, :), transpose(ft.Ω))
        @views P[1:nb, :] .+= ft.ψ'
        wa = atten ? w .* ft.a : w
        @views out[lo:hi] .= (sqrt(2) .* cos.(P[1:nb, :])) * wa
    end
    out
end

# ── (ℓ, η) by held-out predictive error, then final fit on all rows ───────────────────
BLAS.set_num_threads(8)
best = nothing
for ℓ in (4.0, 6.0, 9.0)
    ft = features(ℓ)
    acc = accumulate(ft, .!hold)
    for η in (1e2, 1e3, 1e4)
        w70 = Symmetric(acc.XtX + η * I) \ acc.Xty70
        p = predict(ft, w70, rows[findall(hold)]; atten = true)
        rms = sqrt(mean(abs2, R70[findall(hold)] .- p))
        @printf("  ℓ %4.1f mm  η %8.0f  held-out rms %.3f HU\n", ℓ, η, rms)
        (best === nothing || rms < best.rms) && (global best = (ℓ = ℓ, η = η, rms = rms))
    end
end
@printf("selected ℓ = %.1f mm, η = %.0f (held-out rms %.3f HU)\n", best.ℓ, best.η, best.rms)
ft = features(best.ℓ)
acc = accumulate(ft, trues(length(rows)))
w70 = Symmetric(acc.XtX + best.η * I) \ acc.Xty70
w150 = Symmetric(acc.XtX + best.η * I) \ acc.Xty150

# ── clean field at the fat voxels, cell means, score ─────────────────────────────────
truthHU = pcat_truth_hu(D, 70.0)
dec = pcat_decoder(MODEL)
decode_mean(h70, h150) = wlp_simplex(dec.raw(h70, h150)[2], dec.raw(h70, h150)[3])
FATE = Dict(e => pcat_fat_erode(lab, e).mask for e in ERODES)
inZ(c) = first(ZR) <= c[3] <= last(ZR)
function cell_voxels(g, k, mask)
    labs = Int[shell_label(g, k)]
    k <= K && append!(labs, [fat_label(k, i - 1) for (i, v) in enumerate(VESSELS) if VGROUP[v] == g])
    [c for c in CartesianIndices(lab) if Int(lab[c]) in labs && mask[c] && inZ(c)]
end

results = Dict{Int, Any}()
for e in ERODES
    rowsr = NamedTuple[]
    for g in ("healthy", "diseased"), k in 1:NSHELL
        vs = cell_voxels(g, k, FATE[e])
        length(vs) >= 30 || continue
        c70 = mean([K70[c] for c in vs]) + mean(predict(ft, w70, vs; atten = false))
        c150 = mean([K150[c] for c in vs]) + mean(predict(ft, w150, vs; atten = false))
        t = D.gt[shell_label(g, k)]
        push!(rowsr, (g = g, k = k, tHU = truthHU[shell_label(g, k)], hu = c70, hu150 = c150,
                      t = t, f = decode_mean(c70, c150)))
    end
    hurms = sqrt(mean([(r.hu - r.tHU)^2 for r in rowsr]))
    ccs = [ccc([r.t[i] for r in rowsr], [r.f[i] for r in rowsr]) for i in 1:3]
    @printf("\n=== erode %d px: %d/40 cells ===\n", e, length(rowsr))
    @printf("  HU vs truth: rms %.2f HU, max |Δ| %.2f HU\n", hurms,
            maximum(abs(r.hu - r.tHU) for r in rowsr))
    @printf("  FFD CCC   %8s %8s %8s\n", "water", "lipid", "protein")
    @printf("            %8.4f %8.4f %8.4f\n", ccs...)
    for (nm, i) in (("water", 1), ("lipid", 2), ("protein", 3))
        rmse = sqrt(mean([(r.f[i] - r.t[i])^2 for r in rowsr]))
        bias = mean([r.f[i] - r.t[i] for r in rowsr])
        @printf("      %-8s RMSE %5.2f pp  bias %+5.2f pp\n", nm, 100rmse, 100bias)
    end
    results[e] = (rows = rowsr, ccs = ccs, hurms = hurms)
end

open(joinpath(OUT, "pcat_profile_ffd.csv"), "w") do io
    println(io, "erode,group,shell_mm,truth_HU,ffd_HU70,ffd_HU150,gt_water,gt_lipid,gt_protein," *
                "ffd_water,ffd_lipid,ffd_protein")
    for e in ERODES, r in results[e].rows
        println(io, "$e,$(r.g),$(r.k),$(r.tHU),$(r.hu),$(r.hu150),$(r.t[1]),$(r.t[2]),$(r.t[3])," *
                    "$(r.f[1]),$(r.f[2]),$(r.f[3])")
    end
end
println("csv -> ", joinpath(OUT, "pcat_profile_ffd.csv"))
