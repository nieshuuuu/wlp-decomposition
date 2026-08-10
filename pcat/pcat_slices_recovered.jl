# 1:1 replica of pcat_slices.jl (CT / GT lipid / decoded lipid / difference montage across z),
# with the decode replaced by the per-voxel uniform-fat difference recovery:
#     Hc(v) = TU + (H(v) − H_ref(v)),  f(v) = poly2(Hc70, Hc150) − anchor offset.
# Orientation, crop, scales, and annotations follow pcat_slices.jl exactly (anterior UP via
# reverse(dims=2), never permutedims — see that file's landmark verification).
import CairoMakie as CM
using Statistics: mean, median
using Printf: @printf
include(joinpath(@__DIR__, "pcat_common.jl"))
include(joinpath(@__DIR__, "pcat_orient.jl"))

const D = pcat_load(get(ENV, "PCAT_ACQ", "pcat_acq_shell.jls"))
const DR = pcat_load(get(ENV, "PCAT_ACQ_REF", "pcat_acq_uniform.jls"))
const MODEL = pcat_model()
const NSLICE = 6

m3 = to_clinical_z(pcat_label_grid(D))
const HU70V = to_clinical_z(Float64.(D.hu_lo))      # flipped with the label map, in one place
const HU150V = to_clinical_z(Float64.(D.hu_hi))
const R70V = to_clinical_z(Float64.(DR.hu_lo))
const R150V = to_clinical_z(Float64.(DR.hu_hi))
nz = size(m3, 3)
myo = [let i = findall(x -> 15 <= Int(x) <= 18, m3[:,:,z]); isempty(i) ? -Inf : mean(HU70V[:,:,z][i]) end for z in 1:nz]
plv = let v = sort(filter(isfinite, myo)); median(v[(length(v)÷2+1):end]) end
gd = [z for z in 1:nz if isfinite(myo[z]) && abs(myo[z] - plv) <= 8.0]
ZR = (minimum(gd)+1):(maximum(gd)-1)
ZS = round.(Int, range(first(ZR), last(ZR), NSLICE))
@info "valid z $ZR (clinical z: 1 = cranial); showing slices $ZS"

A = pcat_diff_anchor(R70V, R150V, DR.gt, m3, ZR, MODEL)
@printf("anchor: TU %.2f / %.2f HU, decode offset %+.2f/%+.2f/%+.2f pp\n",
        A.TU70, A.TU150, 100A.off[1], 100A.off[2], 100A.off[3])
dec = pcat_decoder(MODEL)

iscell(l) = (40 <= l <= 75) || (88 <= l <= 127)          # the carved construct (crop, GT)
isfat(l) = iscell(l) || (l == 29 && haskey(DR.gt, 29))    # recovery also paints the >20 mm fat
roi = falses(RECON_N, RECON_N)
for z in ZS, c in CartesianIndices(view(m3,:,:,z)); iscell(Int(m3[c,z])) && (roi[c] = true); end
ys, xs = getindex.(findall(roi),1), getindex.(findall(roi),2)
pad = 18
r1,r2 = max(minimum(ys)-pad,1), min(maximum(ys)+pad,RECON_N)
c1,c2 = max(minimum(xs)-pad,1), min(maximum(xs)+pad,RECON_N)
crop(A) = A[r1:r2, c1:c2]

fig = CM.Figure(size = (1180, 210 * NSLICE + 120))
for (row, z) in enumerate(ZS)
    lab = m3[:,:,z]
    h70 = HU70V[:,:,z]; h150 = HU150V[:,:,z]
    r70 = R70V[:,:,z]; r150 = R150V[:,:,z]
    gtl = fill(NaN, size(lab))
    for i in eachindex(lab)
        l = Int(lab[i]); haskey(D.gt, l) && (gtl[i] = D.gt[l][2])
    end
    # full-field context (the delivered reader), fat overwritten by the difference recovery
    rl = zeros(size(lab)); rp = zeros(size(lab))
    wl = zeros(size(lab)); wp = zeros(size(lab)); val = falses(size(lab))
    for i in eachindex(lab)
        (dec.glo <= h70[i] <= dec.ghi) || continue
        f0, σ = wlp_sigma_f(h70[i], h150[i], MODEL, dec.raw)
        any(isnan, f0) && continue
        rl[i] = f0[2]; rp[i] = f0[3]; wl[i] = 1/σ[2]^2; wp[i] = 1/σ[3]^2; val[i] = true
    end
    tl, tp = wlp_tv!(rl, rp, wl, wp, val; λ = wlp_lambda_map(MODEL, rl, rp, val),
                     iters = dec.iters, eps = dec.eps)
    del = fill(NaN, size(lab))
    for i in eachindex(lab)
        val[i] && (del[i] = wlp_simplex(tl[i], tp[i])[2])
    end
    for i in eachindex(lab)
        isfat(Int(lab[i])) || continue
        f0 = dec.raw(A.TU70 + (h70[i] - r70[i]), A.TU150 + (h150[i] - r150[i]))
        any(isnan, f0) && continue
        del[i] = wlp_simplex(f0[2], f0[3])[2] - A.off[2]
    end
    dif = fill(NaN, size(lab))
    for i in eachindex(lab)
        (!isnan(gtl[i]) && !isnan(del[i])) && (dif[i] = del[i] - gtl[i])
    end
    nvalid = count(!isnan, dif)
    mb = nvalid > 0 ? 100*mean(filter(!isnan, dif)) : NaN

    panels = ((crop(h70), :grays, (-200.0, 150.0), "CT 70 keV"),
              (crop(gtl), :jet, (0.0, 1.0), "GT lipid"),
              (crop(del), :jet, (0.0, 1.0), "recovered lipid"),
              (crop(dif), :balance, (-0.02, 0.02), "recovered − truth (±0.02, clipped)"))
    for (col, (Ap, cmap, rng, ttl)) in enumerate(panels)
        ax = CM.Axis(fig[row, col]; aspect = CM.DataAspect(),
            title = row == 1 ? ttl : "", titlesize = 15,
            ylabel = col == 1 ? (row == 1 ? "z = $z  (cranial)" :
                                 row == NSLICE ? "z = $z  (caudal)" : "z = $z") : "",
            ylabelsize = 13)
        col > 1 && CM.heatmap!(ax, disp(crop(h70)); colormap = :grays,
                               colorrange = (-200.0, 150.0))
        CM.heatmap!(ax, disp(Ap); colormap = cmap, colorrange = rng,
                    nan_color = :transparent)
        CM.hidedecorations!(ax; label = false)
        col == 4 && CM.text!(ax, 0.03, 0.03; space = :relative, align = (:left, :bottom),
            text = "mean $(round(mb, digits=2)) %  (n=$nvalid)", fontsize = 11, color = :black)
    end
end
CM.Label(fig[0, :],
    "PCAT lipid: ground truth vs recovered, $(NSLICE) slices through the heart — " *
    "anterior UP (sternum j≈30, vertebra j≈454), $(round(PX_MM,digits=3)) mm/px, 1 mm slices";
    fontsize = 16, font = :bold)
CM.save(joinpath(OUT, "pcat_slices_recovered.png"), fig; px_per_unit = 2)
println("figure -> ", joinpath(OUT, "pcat_slices_recovered.png"))
