# 1:1 replica of pcat_maps.jl (ground truth vs decoded map, same crop/scales/layout), with the
# decode replaced by the uniform-fat difference recovery, PER VOXEL:
#
#     Hc(v) = TU + (H(v) − H_ref(v))        (chain units; non-fat anatomy and its spill cancel)
#     f(v)  = poly2(Hc70, Hc150) − anchor offset
#
# The map is voxel-level (fat↔fat blur remains visible); it is defined on the fat, so the second
# row is black outside it where the voxel-decode figure showed the full gated field.
import CairoMakie as CM
using Statistics: mean, median
using Printf: @printf
include(joinpath(@__DIR__, "pcat_common.jl"))

const D = pcat_load(get(ENV, "PCAT_ACQ", "pcat_acq_shell.jls"))
const DR = pcat_load(get(ENV, "PCAT_ACQ_REF", "pcat_acq_uniform.jls"))
const MODEL = pcat_model()

m3 = pcat_label_grid(D)
ZR, _ = pcat_valid_z(D, m3; trim = 0)
pcount = [count(x -> 40 <= Int(x) < LUM0, m3[:, :, z]) for z in ZR]
Z = collect(ZR)[argmax(pcount)]
@info "valid z = $ZR; showing slice $Z"

H70V = Float64.(D.hu_lo); H150V = Float64.(D.hu_hi)
R70V = Float64.(DR.hu_lo); R150V = Float64.(DR.hu_hi)
A = pcat_diff_anchor(R70V, R150V, DR.gt, m3, ZR, MODEL)
@printf("anchor: TU %.2f / %.2f HU, decode offset %+.2f/%+.2f/%+.2f pp\n",
        A.TU70, A.TU150, 100A.off[1], 100A.off[2], 100A.off[3])

lab = m3[:, :, Z]
hlo = H70V[:, :, Z]; hhi = H150V[:, :, Z]
rlo = R70V[:, :, Z]; rhi = R150V[:, :, Z]

isfat(l) = (40 <= l <= 75) || (88 <= l <= 127)
dec = pcat_decoder(MODEL)
gtw = fill(NaN, size(lab)); gtl = fill(NaN, size(lab)); gtp = fill(NaN, size(lab))
dew = fill(NaN, size(lab)); del = fill(NaN, size(lab)); dep = fill(NaN, size(lab))
for i in eachindex(lab)
    l = Int(lab[i])
    haskey(D.gt, l) && ((gtw[i], gtl[i], gtp[i]) = D.gt[l])
    isfat(l) || continue
    hc70 = A.TU70 + (hlo[i] - rlo[i]); hc150 = A.TU150 + (hhi[i] - rhi[i])
    f0 = dec.raw(hc70, hc150)
    any(isnan, f0) && continue
    f = collect(wlp_simplex(f0[2], f0[3])) .- A.off
    dew[i], del[i], dep[i] = f
end

pcat = [(40 <= Int(l) < LUM0) || (88 <= Int(l) <= 127) for l in lab]
ys, xs = (getindex.(findall(pcat), 1), getindex.(findall(pcat), 2))
pad = 24
r1, r2 = max(minimum(ys) - pad, 1), min(maximum(ys) + pad, RECON_N)
c1, c2 = max(minimum(xs) - pad, 1), min(maximum(xs) + pad, RECON_N)
crop(A) = A[r1:r2, c1:c2]
disp(A) = reverse(A; dims = 2)

RNG = Dict(:w => (0.0, 1.0), :l => (0.0, 1.0), :p => (0.0, 0.12))
MATS = ((:w, "water", gtw, dew), (:l, "lipid", gtl, del), (:p, "protein", gtp, dep))

fig = CM.Figure(size = (1560, 1420))
for (col, (s, name, GT, DE)) in enumerate(MATS)
    lo, hi = RNG[s]
    ax1 = CM.Axis(fig[1, col]; aspect = CM.DataAspect(),
        title = "ground truth $name\nrange ($lo, $hi)", titlesize = 15)
    CM.heatmap!(ax1, disp(crop(gtw) .* 0 .+ 0.0); colormap = [CM.RGBf(.15,.15,.15)], colorrange = (0,1))
    CM.heatmap!(ax1, disp(crop(GT)); colormap = :jet, colorrange = (lo, hi), nan_color = :transparent)
    CM.hidedecorations!(ax1)
    ax2 = CM.Axis(fig[2, col]; aspect = CM.DataAspect(),
        title = "recovered $name (70/150 keV)", titlesize = 15)
    hm = CM.heatmap!(ax2, disp(crop(DE)); colormap = :jet, colorrange = (lo, hi), nan_color = :black)
    CM.hidedecorations!(ax2)
    CM.Colorbar(fig[4, col], hm; vertical = false, height = 11, label = "volume fraction")
    dif = fill(NaN, size(lab))
    for i in eachindex(lab)
        (pcat[i] && !isnan(DE[i]) && !isnan(GT[i])) && (dif[i] = DE[i] - GT[i])
    end
    ax3 = CM.Axis(fig[3, col]; aspect = CM.DataAspect(),
        title = "recovered − truth, PCAT only\nmean $(round(100*mean(filter(!isnan, dif)), digits=1)) %",
        titlesize = 15)
    CM.heatmap!(ax3, disp(crop(gtw) .* 0 .+ 0.0); colormap = [CM.RGBf(.15,.15,.15)], colorrange = (0,1))
    hd = CM.heatmap!(ax3, disp(crop(dif)); colormap = :balance, colorrange = (-0.4, 0.4),
                     nan_color = :transparent)
    CM.hidedecorations!(ax3)
    col == 3 && CM.Colorbar(fig[3, 4], hd; label = "recovered − truth", width = 12)
end
CM.Label(fig[0, :],
    "PCAT decomposition: ground truth vs recovered map — slice z=$Z, " *
    "$(round(PX_MM, digits=3)) mm/px, 1 mm slice, no iodine, uniform-fat difference estimator (per voxel)";
    fontsize = 18, font = :bold)
CM.save(joinpath(OUT, "pcat_maps_recovered.png"), fig; px_per_unit = 2)
println("figure -> ", joinpath(OUT, "pcat_maps_recovered.png"))

for (s, name, GT, DE) in MATS
    d = [DE[i] - GT[i] for i in eachindex(lab) if pcat[i] && !isnan(DE[i]) && !isnan(GT[i])]
    @printf("%-8s n=%6d  mean(recovered-truth) = %+6.3f   median = %+6.3f\n",
            name, length(d), mean(d), median(d))
end
