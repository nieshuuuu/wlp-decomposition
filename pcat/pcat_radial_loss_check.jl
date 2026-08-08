# Numerical check of the radial-coordinate loss (docs/continuous_penalty_design.md §6):
#
#   L(f, g) = Σ w (f − f⁰)² + μ Σ (f − g(d))² + ν ∫ g″²
#
# on the 20-shell phantom, where the truth IS a function of (group, distance) by construction —
# the oracle upper bound for any smoothing-based reader. Alternating closed forms: g | f is a
# 1-D weighted fit in d (with ~10⁴ voxels per 1 mm bin the smoothing spline degenerates to the
# bin means — ν is irrelevant here and dropped, stated openly), f | g is a per-voxel blend
#   f = (w f⁰ + μ g(d)) / (w + μ).
# Two honest expectations this script verifies rather than asserts:
#   1. per-voxel RMSE collapses toward the g-estimation floor as μ grows;
#   2. SHELL MEANS (and so the 20-layer bias, including the erode-0 boundary PVE) are ~unchanged
#      — the radial loss fixes variance, never bias.
using Statistics: mean
using Printf: @printf
include(joinpath(@__DIR__, "pcat_common.jl"))

const D = pcat_load(get(ENV, "PCAT_ACQ", "pcat_acq_shell.jls"))
const MODEL = pcat_model()

m3 = pcat_label_grid(D)
ZR, _ = pcat_valid_z(D, m3; trim = 1)
lab = m3[:,:,ZR]; H70 = Float64.(D.hu_lo[:,:,ZR]); H150 = Float64.(D.hu_hi[:,:,ZR])

# (group, distance-bin) per gt-labelled voxel, from the label conventions (pcat_common.jl SSoT)
function voxel_bin(l)
    88 <= l <= 107 && return ("healthy", l - 87)
    108 <= l <= 127 && return ("diseased", l - 107)
    if 40 <= l <= 75
        k = K - div(l - 40, 6); i = mod(l - 40, 6) + 1     # invert fat_label(k, i-1)
        return (VGROUP[VESSELS[i]], k)
    end
    nothing
end

# raw poly2 decode + weights, no spatial term (the radial loss replaces it)
d = pcat_decoder(MODEL)
n = 0
idx = CartesianIndex{3}[]; bins = Tuple{String,Int}[]
F0 = NTuple{3,Float64}[]; W = NTuple{3,Float64}[]; GT = NTuple{3,Float64}[]
for c in CartesianIndices(lab)
    l = Int(lab[c]); haskey(D.gt, l) || continue
    b = voxel_bin(l); b === nothing && continue
    (d.glo <= H70[c] <= d.ghi) || continue
    f0, σ = wlp_sigma_f(H70[c], H150[c], MODEL, d.raw)
    any(isnan, f0) && continue
    push!(idx, c); push!(bins, b)
    push!(F0, f0); push!(W, (1/σ[1]^2, 1/σ[2]^2, 1/σ[3]^2)); push!(GT, D.gt[l])
end
const IN8 = pcat_fat_erode(lab, 8).mask
in8 = [IN8[c] for c in idx]
@printf("voxels: %d gt-labelled decodable, %d inside erode 8\n", length(idx), count(in8))

# g | f: per-(group, bin, channel) weighted mean. f | g: per-voxel blend. 3 alternations.
# `gsel` restricts WHICH voxels estimate g (the blend still applies to all) — estimating the
# radial law from the eroded interior only keeps the boundary partial-volume bias out of the
# shrinkage target; bins the mask empties fall back to the all-voxel mean (reported).
function radial_fit(μ; gsel = all_)
    f = [collect(x) for x in F0]
    g = Dict{Tuple{String,Int}, Vector{Float64}}()
    fell_back = Set{Tuple{String,Int}}()
    for _ in 1:3
        sw = Dict{Tuple{String,Int}, Vector{Float64}}(); sf = Dict{Tuple{String,Int}, Vector{Float64}}()
        swa = Dict{Tuple{String,Int}, Vector{Float64}}(); sfa = Dict{Tuple{String,Int}, Vector{Float64}}()
        for v in eachindex(f), ch in 1:3
            b = bins[v]
            haskey(swa, b) || (sw[b] = zeros(3); sf[b] = zeros(3); swa[b] = zeros(3); sfa[b] = zeros(3))
            swa[b][ch] += W[v][ch]; sfa[b][ch] += W[v][ch] * f[v][ch]
            gsel[v] || continue
            sw[b][ch] += W[v][ch]; sf[b][ch] += W[v][ch] * f[v][ch]
        end
        g = Dict(b => (sw[b][1] > 0 ? sf[b] ./ sw[b] : (push!(fell_back, b); sfa[b] ./ swa[b]))
                 for b in keys(swa))
        for v in eachindex(f), ch in 1:3
            f[v][ch] = (W[v][ch] * F0[v][ch] + μ * g[bins[v]][ch]) / (W[v][ch] + μ)
        end
    end
    isempty(fell_back) || @printf("    (g fell back to all-voxel means in %d bins: %s)\n",
                                  length(fell_back), join(sort([string(b) for b in fell_back]), " "))
    # simplex once at the end, like the delivered reader
    for v in eachindex(f)
        fw, fl, fp = wlp_simplex(f[v][2], f[v][3])
        f[v][1] = fw; f[v][2] = fl; f[v][3] = fp
    end
    f, g
end

rms(f, sel, ch) = sqrt(mean([ (f[v][ch] - GT[v][ch])^2 for v in eachindex(f) if sel[v] ]))
shellmean(f, b, ch) = mean([f[v][ch] for v in eachindex(f) if bins[v] == b])

all_ = trues(length(idx))
println("\n  μ        RMSE0 w/l/p              RMSE8 w/l/p              lipid shell-mean drift (max |Δ| vs raw, pp)")
fraw, _ = radial_fit(0.0)
rawmeans = Dict(b => shellmean(fraw, b, 2) for b in unique(bins))
for μ in (0.0, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 1e4)
    f, g = radial_fit(μ)
    drift = maximum(abs(shellmean(f, b, 2) - rawmeans[b]) for b in unique(bins))
    @printf("%7.0f   %6.4f/%6.4f/%6.4f     %6.4f/%6.4f/%6.4f     %6.3f\n", μ,
            rms(f, all_, 1), rms(f, all_, 2), rms(f, all_, 3),
            rms(f, in8, 1), rms(f, in8, 2), rms(f, in8, 3), 100drift)
end

println("\nsame loss, but g estimated from the erode-8 interior only (blend still applied everywhere)")
println("— keeps the boundary partial-volume bias out of the shrinkage target:")
for μ in (30.0, 100.0, 300.0, 1000.0)
    f, g = radial_fit(μ; gsel = in8)
    drift = maximum(abs(shellmean(f, b, 2) - rawmeans[b]) for b in unique(bins))
    @printf("%7.0f   %6.4f/%6.4f/%6.4f     %6.4f/%6.4f/%6.4f     %6.3f\n", μ,
            rms(f, all_, 1), rms(f, all_, 2), rms(f, all_, 3),
            rms(f, in8, 1), rms(f, in8, 2), rms(f, in8, 3), 100drift)
end

# the floor: how well does g itself know the truth? (g-estimation error, per bin, lipid)
gt_by_bin = Dict(b => GT[findfirst(==(b), bins)] for b in unique(bins))
for (nm, sel) in (("all voxels", all_), ("erode-8 interior", in8))
    _, g = radial_fit(1e4; gsel = sel)
    gerr = [abs(g[b][2] - gt_by_bin[b][2]) for b in unique(bins)]
    @printf("\ng(d) from %s vs truth, lipid: mean |Δ| = %.3f pp, max = %.3f pp over %d (group, bin) cells\n",
            nm, 100mean(gerr), 100maximum(gerr), length(gerr))
end
