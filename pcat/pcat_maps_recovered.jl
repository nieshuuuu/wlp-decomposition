# 1:1 replica of pcat_maps.jl (ground truth vs decoded map, same crop/scales/layout), with the
# decode replaced by the uniform-fat difference recovery, PER VOXEL:
#
#     Hc(v) = TU + (H(v) − H_ref(v))        (chain units; non-fat anatomy and its spill cancel)
#     f(v)  = poly2(Hc70, Hc150) − anchor offset
#
# The map is voxel-level (fat↔fat blur remains visible); it is defined on the fat, so the second
# row is black outside it where the voxel-decode figure showed the full gated field.
import CairoMakie as CM
using Statistics: mean, median, quantile, std, cor
using Printf: @printf
include(joinpath(@__DIR__, "pcat_common.jl"))

const D = pcat_load(get(ENV, "PCAT_ACQ", "pcat_acq_shell.jls"))
const DR = pcat_load(get(ENV, "PCAT_ACQ_REF", "pcat_acq_uniform.jls"))
const MODEL = pcat_model()
# PCAT_ERR_SCALE: numeric (fraction units) for a fixed shared scale, or "auto" (default) for a
# per-material robust scale — 98th percentile of |recovered − truth|, rounded up to 1 sig. digit.
const ERRSCALE_ENV = get(ENV, "PCAT_ERR_SCALE", "auto")
function err_scale(dif)
    v = [abs(x) for x in dif if !isnan(x)]
    (isempty(v) || maximum(v) == 0) && return 0.02
    q = quantile(v, 0.98)
    m = 10.0^floor(log10(q))
    ceil(q / m) * m
end
const DIFF_TV = get(ENV, "PCAT_DIFF_TV", "0") == "1"  # weighted TV on the difference-decoded fractions
# PCAT_DIFF_SHRINK: empirical-Bayes shrinkage of each fat voxel toward its own label's
# precision-weighted mean (labels are the phantom's constant-composition units). All weights come
# from the measured difference-field Σ — no free knob, no truth. Effective resolution becomes the
# label scale; on real anatomy this map would smooth away focal deviations (state in captions).
const DIFF_SHRINK = get(ENV, "PCAT_DIFF_SHRINK", "0") == "1"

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

# With PCAT_DIFF_TV the noise model must describe the DIFFERENCE field, not a single scan:
# √2 × this chain's Σ, measured in place from the difference itself (far-from-fat = pure noise).
# The card's σ(HU) is QRM-fitted single-scan — 3× too small in weight for this field.
MODEL_DIFF = if DIFF_TV || DIFF_SHRINK
    fatocc = [(40 <= Int(l) <= 75) || (88 <= Int(l) <= 127) || Int(l) == 29 for l in m3]
    DF = sqrt.(pcat_edt3sq(fatocc, PX_MM, DZ_MM))
    ctr = (size(m3, 1) + 1) / 2
    far = [c for c in CartesianIndices(m3) if DF[c] > 6.0 &&
           hypot((c[1] - ctr) * PX_MM, (c[2] - ctr) * PX_MM) < 70.0 &&
           first(ZR) <= c[3] <= last(ZR)]
    dd70 = [H70V[c] - R70V[c] for c in far]; dd150 = [H150V[c] - R150V[c] for c in far]
    σ70m, σ150m, ρm = std(dd70), std(dd150), cor(dd70, dd150)
    @printf("difference-field noise, measured in place: σ70 %.2f  σ150 %.2f  ρ %.3f\n",
            σ70m, σ150m, ρm)
    M2 = deepcopy(MODEL)
    M2["noise"]["sigma_quad_low"]  = [0.0, 0.0, σ70m]
    M2["noise"]["sigma_quad_high"] = [0.0, 0.0, σ150m]
    M2["noise"]["rho"] = ρm
    M2
else
    MODEL
end

lab = m3[:, :, Z]
hlo = H70V[:, :, Z]; hhi = H150V[:, :, Z]
rlo = R70V[:, :, Z]; rhi = R150V[:, :, Z]

isfat(l) = (40 <= l <= 75) || (88 <= l <= 127) || (l == 29 && haskey(DR.gt, 29))
dec = pcat_decoder(MODEL)
gtw = fill(NaN, size(lab)); gtl = fill(NaN, size(lab)); gtp = fill(NaN, size(lab))
dew = fill(NaN, size(lab)); del = fill(NaN, size(lab)); dep = fill(NaN, size(lab))
# full-field context: the delivered reader (poly2 + coupled Huber-TV), exactly as pcat_maps.jl —
# the difference recovery is only defined on the fat, and its difference is ~0 elsewhere
rl = zeros(size(lab)); rp = zeros(size(lab))
wl = zeros(size(lab)); wp = zeros(size(lab)); val = falses(size(lab))
for i in eachindex(lab)
    (dec.glo <= hlo[i] <= dec.ghi) || continue
    f0, σ = wlp_sigma_f(hlo[i], hhi[i], MODEL, dec.raw)
    any(isnan, f0) && continue
    rl[i] = f0[2]; rp[i] = f0[3]; wl[i] = 1/σ[2]^2; wp[i] = 1/σ[3]^2; val[i] = true
end
tl, tp = wlp_tv!(rl, rp, wl, wp, val; λ = wlp_lambda_map(MODEL, rl, rp, val),
                 iters = dec.iters, eps = dec.eps)
for i in eachindex(lab)
    val[i] && ((dew[i], del[i], dep[i]) = wlp_simplex(tl[i], tp[i]))
end
# full-volume precision-weighted per-label means of the unclamped difference decode; labels are
# the phantom's constant-composition units, so the truth is constant within each
GBAR = if DIFF_SHRINK
    Sl = Dict{Int,Float64}(); Sp = Dict{Int,Float64}(); Wt = Dict{Int,Float64}()
    for z in ZR, cc in CartesianIndices((size(m3, 1), size(m3, 2)))
        l = Int(m3[cc[1], cc[2], z])
        isfat(l) || continue
        h70 = A.TU70 + (Float64(H70V[cc[1], cc[2], z]) - Float64(R70V[cc[1], cc[2], z]))
        h150 = A.TU150 + (Float64(H150V[cc[1], cc[2], z]) - Float64(R150V[cc[1], cc[2], z]))
        f0, σ = wlp_sigma_f(h70, h150, MODEL_DIFF, dec.raw)
        any(isnan, f0) && continue
        w = 1 / (σ[2]^2 + σ[3]^2)
        Sl[l] = get(Sl, l, 0.0) + w * f0[2]; Sp[l] = get(Sp, l, 0.0) + w * f0[3]
        Wt[l] = get(Wt, l, 0.0) + w
    end
    Dict(l => (fl = Sl[l] / Wt[l], fp = Sp[l] / Wt[l], winfo = Wt[l]) for l in keys(Wt))
else
    nothing
end

# fat voxels: the uniform-fat difference recovery replaces the reader. With PCAT_DIFF_TV=1 the
# delivered reader's weighted TV runs on the difference-decoded UNCLAMPED fractions before the
# simplex — smoothing ahead of the clamp is what removes the rectification (Jensen) bias, and on
# the difference field the boundary bias TV used to smear is already cancelled.
rl2 = zeros(size(lab)); rp2 = zeros(size(lab))
wl2 = zeros(size(lab)); wp2 = zeros(size(lab)); val2 = falses(size(lab))
for i in eachindex(lab)
    l = Int(lab[i])
    haskey(D.gt, l) && ((gtw[i], gtl[i], gtp[i]) = D.gt[l])
    isfat(l) || continue
    hc70 = A.TU70 + (hlo[i] - rlo[i]); hc150 = A.TU150 + (hhi[i] - rhi[i])
    if DIFF_SHRINK
        f0, σ = wlp_sigma_f(hc70, hc150, MODEL_DIFF, dec.raw)
        (any(isnan, f0) || !haskey(GBAR, l)) && continue
        g = GBAR[l]
        w = 1 / (σ[2]^2 + σ[3]^2)
        fl = (w * f0[2] + g.winfo * g.fl) / (w + g.winfo)
        fp = (w * f0[3] + g.winfo * g.fp) / (w + g.winfo)
        f = collect(wlp_simplex(fl, fp)) .- A.off
        dew[i], del[i], dep[i] = f
    elseif DIFF_TV
        f0, σ = wlp_sigma_f(hc70, hc150, MODEL_DIFF, dec.raw)
        any(isnan, f0) && continue
        rl2[i] = f0[2]; rp2[i] = f0[3]; wl2[i] = 1/σ[2]^2; wp2[i] = 1/σ[3]^2; val2[i] = true
    else
        f0 = dec.raw(hc70, hc150)
        any(isnan, f0) && continue
        f = collect(wlp_simplex(f0[2], f0[3])) .- A.off
        dew[i], del[i], dep[i] = f
    end
end
if DIFF_TV && !DIFF_SHRINK
    tl2, tp2 = wlp_tv!(rl2, rp2, wl2, wp2, val2; λ = wlp_lambda_map(MODEL, rl2, rp2, val2),
                       iters = dec.iters, eps = dec.eps)
    for i in eachindex(lab)
        val2[i] || continue
        f = collect(wlp_simplex(tl2[i], tp2[i])) .- A.off
        dew[i], del[i], dep[i] = f
    end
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

# ONE shared error scale across the three materials (auto = max of their robust scales)
ALLDIF = map(MATS) do (s, name, GT, DE)
    dif = fill(NaN, size(lab))
    for i in eachindex(lab)
        (pcat[i] && !isnan(DE[i]) && !isnan(GT[i])) && (dif[i] = DE[i] - GT[i])
    end
    dif
end
S_ERR = ERRSCALE_ENV == "auto" ? maximum(err_scale.(ALLDIF)) : parse(Float64, ERRSCALE_ENV)

fig = CM.Figure(size = (1560, 1420))
for (col, (s, name, GT, DE)) in enumerate(MATS)
    lo, hi = RNG[s]
    ax1 = CM.Axis(fig[1, col]; aspect = CM.DataAspect(),
        title = "ground truth $name\nrange ($lo, $hi)", titlesize = 15)
    CM.heatmap!(ax1, disp(crop(gtw) .* 0 .+ 0.0); colormap = [CM.RGBf(.15,.15,.15)], colorrange = (0,1))
    CM.heatmap!(ax1, disp(crop(GT)); colormap = :jet, colorrange = (lo, hi), nan_color = :transparent)
    CM.hidedecorations!(ax1)
    ax2 = CM.Axis(fig[2, col]; aspect = CM.DataAspect(),
        title = "recovered $name (70/150 keV)\nfat = difference recovery$(DIFF_SHRINK ? " + EB shrink" : DIFF_TV ? " + TV" : ""); elsewhere = poly2+TV reader", titlesize = 15)
    hm = CM.heatmap!(ax2, disp(crop(DE)); colormap = :jet, colorrange = (lo, hi), nan_color = :black)
    CM.hidedecorations!(ax2)
    CM.Colorbar(fig[4, col], hm; vertical = false, height = 11, label = "volume fraction")
    dif = ALLDIF[col]
    ax3 = CM.Axis(fig[3, col][1, 1]; aspect = CM.DataAspect(),
        title = "recovered − truth, PCAT only (±$(round(100S_ERR, sigdigits=2)) %, clipped)\nmean $(round(100*mean(filter(!isnan, dif)), digits=2)) %",
        titlesize = 15)
    CM.heatmap!(ax3, disp(crop(gtw) .* 0 .+ 0.0); colormap = [CM.RGBf(.15,.15,.15)], colorrange = (0,1))
    hd = CM.heatmap!(ax3, disp(crop(100 .* dif)); colormap = :balance,
                     colorrange = (-100S_ERR, 100S_ERR),
                     nan_color = :transparent)   # out-of-range saturates at the end colours
    CM.hidedecorations!(ax3)
    col == 3 && CM.Colorbar(fig[3, col][1, 2], hd; label = "recovered − truth (%)", width = 10)
end
CM.Label(fig[0, :],
    "PCAT decomposition: ground truth vs recovered map — slice z=$Z, " *
    "$(round(PX_MM, digits=3)) mm/px, 1 mm slice, no iodine, uniform-fat difference estimator (per voxel)";
    fontsize = 18, font = :bold)
CM.save(joinpath(OUT, "pcat_maps_recovered.png"), fig; px_per_unit = 2)
println("figure -> ", joinpath(OUT, "pcat_maps_recovered.png"))

for (s, name, GT, DE) in MATS
    d = [DE[i] - GT[i] for i in eachindex(lab) if pcat[i] && !isnan(DE[i]) && !isnan(GT[i])]
    @printf("%-8s n=%6d  mean(recovered-truth) = %+6.3f   median = %+6.3f   rms = %6.3f   p98|err| = %6.3f\n",
            name, length(d), mean(d), median(d), sqrt(mean(abs2, d)),
            quantile([abs(x) for x in d], 0.98))
end
# per-label means: does the map's smoothing/shrinkage bias the region-level deliverable?
let labs = unique(Int(lab[i]) for i in eachindex(lab) if pcat[i])
    for (s, name, GT, DE) in MATS
        gm = Float64[]; mm = Float64[]
        for l in labs
            idx = [i for i in eachindex(lab) if Int(lab[i]) == l && pcat[i] &&
                   !isnan(DE[i]) && !isnan(GT[i])]
            length(idx) >= 30 || continue
            push!(gm, mean(GT[idx])); push!(mm, mean(DE[idx]))
        end
        @printf("per-label means %-8s n=%3d  CCC %.4f  bias %+5.2f pp\n",
                name, length(gm), ccc(gm, mm), 100 * mean(mm .- gm))
    end
end
