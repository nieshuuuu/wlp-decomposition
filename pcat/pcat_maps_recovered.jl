# Recovered-composition map from the difference estimator, in the pcat_maps.jl layout — ground
# truth vs recovered vs (recovered − truth), same crop, same colour conventions.
#
# The difference estimator recovers per-(group, shell) compositions (the construct's native
# resolution — composition depends on distance and group only), so the recovered map is those 40
# cell values painted onto the exact geometry. Two difference rows: the legacy ±0.4 scale of the
# voxel-decode figure (for direct comparison against poly2+TV's ±13 pp speckle) and a ±0.02 scale
# where the residual structure becomes visible at all.
import CairoMakie as CM
using Statistics: mean
using Printf: @printf
include(joinpath(@__DIR__, "pcat_common.jl"))

const D = pcat_load(get(ENV, "PCAT_ACQ", "pcat_acq_shell.jls"))
const DIFF_CSV = joinpath(OUT, "pcat_profile_diff.csv")
const ERODE_USE = 0

function cell_of(l)
    88 <= l <= 107 && return ("healthy", l - 87)
    108 <= l <= 127 && return ("diseased", l - 107)
    if 40 <= l <= 75
        k = K - div(l - 40, 6); i = mod(l - 40, 6) + 1
        return (VGROUP[VESSELS[i]], k)
    end
    nothing
end

rec = Dict{Tuple{String,Int}, NTuple{3,Float64}}()
for ln in eachline(DIFF_CSV)
    startswith(ln, "erode") && continue
    f = split(ln, ',')
    parse(Int, f[1]) == ERODE_USE || continue
    rec[(f[2], parse(Int, f[3]))] = (parse(Float64, f[10]), parse(Float64, f[11]), parse(Float64, f[12]))
end
@printf("recovered cells loaded: %d (erode %d)\n", length(rec), ERODE_USE)

m3 = pcat_label_grid(D)
ZR, _ = pcat_valid_z(D, m3; trim = 1)
# the slice with the most PCAT, same rule as pcat_maps.jl
pcount = [count(x -> 40 <= Int(x) < 82, m3[:, :, z]) for z in ZR]
Z = collect(ZR)[argmax(pcount)]
lab = m3[:, :, Z]
@info "slice z = $Z"

gtm_ = [fill(NaN, size(lab)) for _ in 1:3]; rc_ = [fill(NaN, size(lab)) for _ in 1:3]
for c in eachindex(lab)
    l = Int(lab[c]); cell = cell_of(l)
    cell === nothing && continue
    t = D.gt[l]
    haskey(rec, cell) || continue
    r = rec[cell]
    for i in 1:3
        gtm_[i][c] = t[i]; rc_[i][c] = r[i]
    end
end

pcat = [cell_of(Int(l)) !== nothing for l in lab]
ys, xs = (getindex.(findall(pcat), 1), getindex.(findall(pcat), 2))
pad = 24
r1, r2 = max(minimum(ys) - pad, 1), min(maximum(ys) + pad, RECON_N)
c1, c2 = max(minimum(xs) - pad, 1), min(maximum(xs) + pad, RECON_N)
crop(A) = A[r1:r2, c1:c2]
disp(A) = reverse(A; dims = 2)                       # anterior up (pcat_orient convention)

RNG = Dict(1 => (0.0, 1.0), 2 => (0.0, 1.0), 3 => (0.0, 0.12))
NAMES = ("water", "lipid", "protein")
fig = CM.Figure(size = (1560, 1900))
for col in 1:3
    lo, hi = RNG[col]
    ax1 = CM.Axis(fig[1, col]; aspect = CM.DataAspect(),
        title = "ground truth $(NAMES[col])\nrange ($lo, $hi)", titlesize = 15)
    CM.heatmap!(ax1, disp(crop(gtm_[1]) .* 0 .+ 0.0); colormap = [CM.RGBf(.15,.15,.15)], colorrange = (0,1))
    CM.heatmap!(ax1, disp(crop(gtm_[col])); colormap = :jet, colorrange = (lo, hi), nan_color = :transparent)
    CM.hidedecorations!(ax1)
    ax2 = CM.Axis(fig[2, col]; aspect = CM.DataAspect(),
        title = "recovered (difference estimator, per shell)", titlesize = 15)
    CM.heatmap!(ax2, disp(crop(gtm_[1]) .* 0 .+ 0.0); colormap = [CM.RGBf(.15,.15,.15)], colorrange = (0,1))
    hm = CM.heatmap!(ax2, disp(crop(rc_[col])); colormap = :jet, colorrange = (lo, hi), nan_color = :transparent)
    CM.hidedecorations!(ax2)
    CM.Colorbar(fig[6, col], hm; vertical = false, height = 11, label = "volume fraction")
    dif = crop(rc_[col]) .- crop(gtm_[col])
    mn = 100 * mean(filter(!isnan, dif))
    for (row, rng, note) in ((3, 0.4, "legacy ±0.40 scale of the voxel-decode figure"),
                             (4, 0.02, "±0.02 scale"))
        ax = CM.Axis(fig[row, col]; aspect = CM.DataAspect(),
            title = row == 3 ? "recovered − truth, mean $(round(mn, digits=2)) %\n($note)" : "($note)",
            titlesize = 14)
        CM.heatmap!(ax, disp(crop(gtm_[1]) .* 0 .+ 0.0); colormap = [CM.RGBf(.15,.15,.15)], colorrange = (0,1))
        hd = CM.heatmap!(ax, disp(dif); colormap = :balance, colorrange = (-rng, rng),
                         nan_color = :transparent)
        CM.hidedecorations!(ax)
        col == 3 && CM.Colorbar(fig[row, 4], hd; label = "recovered − truth", width = 12)
    end
end
CM.Label(fig[0, :],
    "PCAT composition: ground truth vs difference-estimator recovery — slice z=$Z, " *
    "$(round(PX_MM, digits=3)) mm/px; recovery is per (group, shell) cell (erode $ERODE_USE input)";
    fontsize = 18, font = :bold)
CM.save(joinpath(OUT, "pcat_maps_recovered.png"), fig; px_per_unit = 2)
println("figure -> ", joinpath(OUT, "pcat_maps_recovered.png"))
