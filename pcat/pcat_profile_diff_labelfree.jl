# LABEL-FREE difference estimator — the geometry-robustness rehearsal.
#
# The estimator below never touches the phantom's label grid: fat is segmented from the actual
# image (HU gate), vessels are segmented from the image (non-fat tubes embedded in fat), the
# distance coordinate is an image EDT, cells are (vessel-component, 1 mm distance bin), and the
# anchor is measured on the reference's own image-segmented fat. Labels enter ONLY in scoring
# (truth per cell = mean ground truth over the cell's voxels).
#
# Purpose: measure how much of pcat_profile_diff.jl's accuracy is bought with known geometry.
import CairoMakie as CM
using Statistics: mean, quantile
using LinearAlgebra: qr, ColumnNorm
using Printf: @printf
include(joinpath(@__DIR__, "pcat_common.jl"))

const D = pcat_load(get(ENV, "PCAT_ACQ", "pcat_acq_shell.jls"))
const DR = pcat_load(get(ENV, "PCAT_ACQ_REF", "pcat_acq_uniform_k3.jls"))
const MODEL = pcat_model()
D.slab == DR.slab || error("actual and reference acquisitions carry different phantoms")

H70 = Float64.(D.hu_lo); H150 = Float64.(D.hu_hi)
R70 = Float64.(DR.hu_lo); R150 = Float64.(DR.hu_hi)
m3 = pcat_label_grid(D)                 # SCORING ONLY — never read by the estimator
ZR, _ = pcat_valid_z(D, m3; trim = 1)   # z validity via myocardium plateau (image-side rule)
NX, NY, NZ = size(H70)
const CTR = (NX + 1) / 2
inFOV(i, j) = hypot((i - CTR) * PX_MM, (j - CTR) * PX_MM) < 70.0
inZ(z) = first(ZR) <= z <= last(ZR)

# ── image-side segmentation (no labels) ───────────────────────────────────────────────
# fat: the clinical adipose gate on the ACTUAL image
fatmask = falses(NX, NY, NZ)
for z in 1:NZ, j in 1:NY, i in 1:NX
    fatmask[i, j, z] = inZ(z) && inFOV(i, j) && -190.0 <= H70[i, j, z] <= -30.0
end
# vessels: non-fat, non-lung voxels whose neighborhood is fat-dominated (tubes inside the pad)
Bfat = pcat_blur3(Float64.(fatmask), 2.0, 1.0)
vess = falses(NX, NY, NZ)
for z in 1:NZ, j in 1:NY, i in 1:NX
    vess[i, j, z] = inZ(z) && inFOV(i, j) && H70[i, j, z] > -30.0 && Bfat[i, j, z] > 0.45
end
# 6-connected components; keep components spanning ≥ 8 slices (tubes, not specks)
function flood_components(mask)
    nx, ny, nz = size(mask)
    cc = zeros(Int32, nx, ny, nz)
    n = 0
    stack = Vector{NTuple{3,Int}}()
    for z in 1:nz, j in 1:ny, i in 1:nx
        (mask[i, j, z] && cc[i, j, z] == 0) || continue
        n += 1
        push!(stack, (i, j, z)); cc[i, j, z] = n
        while !isempty(stack)
            (a, b, c) = pop!(stack)
            for (da, db, dc) in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1))
                p, q, r = a+da, b+db, c+dc
                (1 <= p <= nx && 1 <= q <= ny && 1 <= r <= nz) || continue
                (mask[p, q, r] && cc[p, q, r] == 0) || continue
                cc[p, q, r] = Int32(n); push!(stack, (p, q, r))
            end
        end
    end
    (cc, n)
end
# morphological closing before labelling: bridge 1-voxel gaps (recon slices break thin tubes),
# then assign component ids back to the original vessel voxels
dv = pcat_edt3sq(vess, PX_MM, DZ_MM)
vdil = [dv[i] <= (1.5 * PX_MM)^2 for i in eachindex(dv)]
vdil = reshape(vdil, size(vess))
compd, ncomp = flood_components(vdil)
comp = zeros(Int32, NX, NY, NZ)
for i in eachindex(vess)
    vess[i] && (comp[i] = compd[i])
end
zspan = Dict{Int,Set{Int}}(); csize = Dict{Int,Int}()
for z in 1:NZ, j in 1:NY, i in 1:NX
    c = Int(comp[i, j, z]); c == 0 && continue
    push!(get!(zspan, c, Set{Int}()), z); csize[c] = get(csize, c, 0) + 1
end
keep = sort([c for c in keys(zspan) if length(zspan[c]) >= 8 && csize[c] >= 200])
cmap = Dict(c => n for (n, c) in enumerate(keep))
NV = length(keep)
@printf("image segmentation: %d vessel components kept (of %d), sizes %s\n",
        NV, ncomp, join([csize[c] for c in keep], ", "))
vkeep = falses(NX, NY, NZ)
for z in 1:NZ, j in 1:NY, i in 1:NX
    c = Int(comp[i, j, z])
    vkeep[i, j, z] = c != 0 && haskey(cmap, c)
end

# distance coordinate: image EDT to the union of kept vessels (matches the truth's construction
# in spirit — distance to the coronaries — but derived purely from the image)
DVES = sqrt.(pcat_edt3sq(vkeep, PX_MM, DZ_MM))
# nearest kept component, via per-component EDT (NV is small)
NEAR = zeros(Int8, NX, NY, NZ)
let best = fill(Inf, NX, NY, NZ)
    for (n, c) in enumerate(keep)
        vc = falses(NX, NY, NZ)
        for z in 1:NZ, j in 1:NY, i in 1:NX
            vc[i, j, z] = Int(comp[i, j, z]) == c
        end
        dd = pcat_edt3sq(vc, PX_MM, DZ_MM)
        for idx in eachindex(dd)
            dd[idx] < best[idx] && (best[idx] = dd[idx]; NEAR[idx] = Int8(n))
        end
    end
end

# cells: (component, shell 1..20) + one far-fat cell (d > 20 mm)
const NSH = 20
cellid(n, k) = (n - 1) * NSH + k
const NCELL = NV * NSH + 1
FARCELL = NCELL
cellof = zeros(Int16, NX, NY, NZ)
for z in 1:NZ, j in 1:NY, i in 1:NX
    fatmask[i, j, z] || continue
    d = DVES[i, j, z]
    cellof[i, j, z] = d > NSH ? Int16(FARCELL) : Int16(cellid(Int(NEAR[i, j, z]), max(1, ceil(Int, d))))
end

# ── the estimator (same machinery as pcat_profile_diff.jl, image-derived geometry) ────
# binary erosion of the image fat mask via EDT of its complement
function erode_mask(mask, epx)
    epx == 0 && return copy(mask)
    dc = pcat_edt3sq(.!mask, PX_MM, DZ_MM)
    out = falses(size(mask))
    thr = (epx * PX_MM)^2
    for i in eachindex(mask)
        out[i] = mask[i] && dc[i] > thr
    end
    out
end
FATE = Dict(e => erode_mask(fatmask, e) for e in (0, 2))
rois = Vector{Vector{CartesianIndex{3}}}(); roicell = Int[]
for r in 1:NCELL, e in (0, 2)
    vs = [c for c in CartesianIndices(cellof) if Int(cellof[c]) == r && FATE[e][c]]
    length(vs) >= 30 && (push!(rois, vs); push!(roicell, r))
end
nvox = [length(r) for r in rois]
@printf("%d ROIs over %d cells\n", length(rois), NCELL)

# occupancy is the segmented mask itself (voxel-level; no sub-voxel labels available)
NZF = [(idx = Int32[],) for _ in 1:NCELL]
for (li, c) in enumerate(CartesianIndices(cellof))
    r = Int(cellof[c]); r != 0 && push!(NZF[r].idx, Int32(li))
end
function build_W(rois, σxy, σz)
    W = zeros(length(rois), NCELL)
    A = zeros(Float64, NX, NY, NZ)
    for (i, roi) in enumerate(rois)
        fill!(A, 0.0)
        for c in roi; A[c] = 1.0; end
        B = pcat_blur3(A, σxy, σz)
        for r in 1:NCELL
            s = 0.0
            for q in NZF[r].idx; s += B[q]; end
            W[i, r] = s / length(roi)
        end
    end
    W
end

# smooth per-component hat basis over the distance bins + far-fat free column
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
Bg = [hatval(Float64(k), j) for k in 1:NSH, j in eachindex(KNOTS)]
NB = length(KNOTS)
function solve_lf(W, m, nvox)
    rw = sqrt.(Float64.(nvox))
    Xs = zeros(size(W, 1), NV * NB + 1)
    for i in axes(W, 1), n in 1:NV, j in 1:NB
        Xs[i, (n-1)*NB + j] = sum(W[i, cellid(n, k)] * Bg[k, j] for k in 1:NSH)
    end
    Xs[:, end] = W[:, FARCELL]
    Xw = rw .* Xs
    keepc = [j for j in axes(Xw, 2) if sum(abs, view(Xw, :, j)) > 1e-10]
    a = fill(NaN, size(Xw, 2))
    a[keepc] = qr(Xw[:, keepc], ColumnNorm()) \ (rw .* m)
    t = fill(NaN, NCELL)
    for n in 1:NV, k in 1:NSH
        t[cellid(n, k)] = sum(Bg[k, j] * a[(n-1)*NB + j] for j in 1:NB)
    end
    t[FARCELL] = a[end]
    t
end

# anchor from the reference's own image-segmented deep fat NEAR THE VESSELS — body-wall fat is
# not uniformized in the reference and must not enter the anchor (self-limiting via the image's
# own detected vessels; no labels)
uref = unique(values(DR.gt)); length(uref) == 1 || error("reference gt not uniform")
deepfat = erode_mask(fatmask, 8)
for c in CartesianIndices(deepfat)
    deepfat[c] = deepfat[c] && DVES[c] <= 20.0
end
TU70 = mean(R70[c] for c in CartesianIndices(deepfat) if deepfat[c])
TU150 = mean(R150[c] for c in CartesianIndices(deepfat) if deepfat[c])
dec = pcat_decoder(MODEL)
f_at = collect(wlp_simplex(dec.raw(TU70, TU150)[2], dec.raw(TU70, TU150)[3]))
F_OFF = f_at .- collect(uref[1])
@printf("anchor (image-segmented): TU %.2f / %.2f HU, F_OFF %+.2f/%+.2f/%+.2f pp\n",
        TU70, TU150, 100F_OFF[1], 100F_OFF[2], 100F_OFF[3])

md70 = [mean(H70[c] - R70[c] for c in r) for r in rois]
md150 = [mean(H150[c] - R150[c] for c in r) for r in rois]
σk = Tuple(parse.(Float64, split(get(ENV, "PCAT_LF_SIGMA", "0.45,0.4"), ",")))
W = build_W(rois, σk...)
t70 = solve_lf(W, md70, nvox); t150 = solve_lf(W, md150, nvox)

# ── scoring (labels allowed from here on) ─────────────────────────────────────────────
# PCAT-only truth (same scoring region as the label-based pipeline)
gtvol = (w = fill(NaN, NX, NY, NZ), l = fill(NaN, NX, NY, NZ), p = fill(NaN, NX, NY, NZ))
for c in CartesianIndices(m3)
    l = Int(m3[c])
    ((40 <= l < LUM0) || (88 <= l <= 127)) || continue
    haskey(D.gt, l) || continue
    gtvol.w[c], gtvol.l[c], gtvol.p[c] = D.gt[l]
end
gm = zeros(NCELL, 3); mm = zeros(NCELL, 3); gn = zeros(Int, NCELL)
for c in CartesianIndices(cellof)
    r = Int(cellof[c]); r == 0 && continue
    isnan(gtvol.w[c]) && continue
    gn[r] += 1
    gm[r, 1] += gtvol.w[c]; gm[r, 2] += gtvol.l[c]; gm[r, 3] += gtvol.p[c]
end
rows = NamedTuple[]
for r in 1:NCELL
    (gn[r] >= 200 && !isnan(t70[r])) || continue
    hu70 = TU70 + t70[r]; hu150 = TU150 + t150[r]
    f = collect(wlp_simplex(dec.raw(hu70, hu150)[2], dec.raw(hu70, hu150)[3])) .- F_OFF
    push!(rows, (r = r, g = (gm[r, :] ./ gn[r]), f = f, n = gn[r]))
end
@printf("\nscored cells: %d (n ≥ 200 truth voxels)\n", length(rows))
for (nm, i) in (("water", 1), ("lipid", 2), ("protein", 3))
    g = [row.g[i] for row in rows]; f = [row.f[i] for row in rows]
    @printf("%-8s CCC %.4f  RMSE %5.2f pp  bias %+5.2f pp\n",
            nm, ccc(g, f), 100 * sqrt(mean(abs2, f .- g)), 100 * mean(f .- g))
end

# per-voxel: EB shrinkage to image-derived cell means of the difference decode
Sl = zeros(NCELL); Sp = zeros(NCELL); Wt = zeros(NCELL)
FV = Dict{CartesianIndex{3},Tuple{Float64,Float64,Float64}}()
for c in CartesianIndices(cellof)
    r = Int(cellof[c]); r == 0 && continue
    h70 = TU70 + (H70[c] - R70[c]); h150 = TU150 + (H150[c] - R150[c])
    f0, σ = wlp_sigma_f(h70, h150, MODEL, dec.raw)
    any(isnan, f0) && continue
    w = 1 / (σ[2]^2 + σ[3]^2)
    Sl[r] += w * f0[2]; Sp[r] += w * f0[3]; Wt[r] += w
    FV[c] = (f0[2], f0[3], w)
end
errs = (Float64[], Float64[], Float64[])
for (c, (fl0, fp0, w)) in FV
    r = Int(cellof[c])
    Wt[r] > 0 || continue
    isnan(gtvol.w[c]) && continue
    fl = (w * fl0 + Wt[r] * Sl[r] / Wt[r]) / (w + Wt[r])
    fp = (w * fp0 + Wt[r] * Sp[r] / Wt[r]) / (w + Wt[r])
    f = collect(wlp_simplex(fl, fp)) .- F_OFF
    push!(errs[1], f[1] - gtvol.w[c]); push!(errs[2], f[2] - gtvol.l[c]); push!(errs[3], f[3] - gtvol.p[c])
end
println("\nper-voxel, EB shrinkage to IMAGE-derived cells (n = $(length(errs[1]))):")
for (nm, i) in (("water", 1), ("lipid", 2), ("protein", 3))
    d = errs[i]
    @printf("%-8s mean %+6.3f  rms %6.3f  p98|err| %6.3f\n",
            nm, mean(d), sqrt(mean(abs2, d)), quantile(abs.(d), 0.98))
end

# ── PRIOR-FREE replication: the profile straight from the scans, nothing added ────────
# No basis, no W, no shrinkage, no partition prior: profile(d) = plain mean of the anchored
# difference Hc = TU + (H − R̄) over image-segmented fat in each 1 mm image-EDT bin. The
# healthy/diseased split of components is DISPLAY grouping only (truth majority — scoring side).
cnt2 = zeros(Int, NV, 2)
for c in CartesianIndices(m3)
    (fatmask[c] && NEAR[c] != 0) || continue
    l = Int(m3[c])
    88 <= l <= 107 && (cnt2[Int(NEAR[c]), 1] += 1)
    108 <= l <= 127 && (cnt2[Int(NEAR[c]), 2] += 1)
end
grp = [cnt2[n, 1] >= cnt2[n, 2] ? 1 : 2 for n in 1:NV]
prof70 = zeros(2, NSH); npr = zeros(Int, 2, NSH)
for c in CartesianIndices(cellof)
    r = Int(cellof[c]); (r == 0 || r == FARCELL) && continue
    k = clamp(ceil(Int, DVES[c]), 1, NSH)
    g = grp[Int(NEAR[c])]
    prof70[g, k] += TU70 + (H70[c] - R70[c]); npr[g, k] += 1
end
prof70 ./= max.(npr, 1)
# truth curves in chain units (labels — scoring/display only)
TU70_TH = huof(wlpmat(uref[1]...), 70.0)
off = TU70 - TU70_TH
th70 = zeros(2, NSH)
for k in 1:NSH
    th70[1, k] = huof(wlpmat(D.gt[87 + k]...), 70.0) + off
    th70[2, k] = huof(wlpmat(D.gt[107 + k]...), 70.0) + off
end
println("\nPRIOR-FREE binned profile vs chain-unit truth (bins with n ≥ 200):")
for (g, nm) in ((1, "healthy"), (2, "diseased"))
    ks = [k for k in 1:NSH if npr[g, k] >= 200]
    d = [prof70[g, k] - th70[g, k] for k in ks]
    @printf("%-9s bins %2d  rms %5.2f HU  max|err| %5.2f HU\n", nm, length(ks),
            sqrt(mean(abs2, d)), maximum(abs.(d)))
end
fig = CM.Figure(size = (620, 560))
ax = CM.Axis(fig[1, 1]; title = "prior-free: binned image-EDT difference profile vs truth",
             xlabel = "image distance bin (mm)", ylabel = "HU at 70 keV", xticks = 1:2:20)
for (g, col) in ((1, CM.RGBf(.20,.45,.80)), (2, CM.RGBf(.85,.20,.18)))
    ks = [k for k in 1:NSH if npr[g, k] >= 200]
    CM.lines!(ax, Float64.(ks), [th70[g, k] for k in ks]; color = col, linestyle = :dash, linewidth = 2)
    CM.scatterlines!(ax, Float64.(ks), [prof70[g, k] for k in ks]; color = col, linewidth = 2.4, markersize = 7)
end
CM.text!(ax, 0.02, 0.03; space = :relative, align = (:left, :bottom), fontsize = 10, color = :gray35,
         text = "solid = binned measurement (image geometry only)\ndash = truth in chain units")
CM.save(joinpath(OUT, "pcat_profile_from_ct.png"), fig; px_per_unit = 2)
println("figure -> ", joinpath(OUT, "pcat_profile_from_ct.png"))
