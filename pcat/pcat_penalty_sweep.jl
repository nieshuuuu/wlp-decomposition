# λ selection for the penalty-class comparison on the 20-shell phantom: Huber-TV (L1, the
# delivered reader) vs L2 (quadratic gradient). The phantom truth is a CONTINUOUS radial
# composition gradient, so the penalty whose prior matches that class should win — this script
# measures whether it does instead of asserting it.
#
# Protocol: ORACLE tuning for BOTH penalties, stated openly. Each penalty gets a coarse log-λ grid
# plus one refinement pass around its argmin; the objective is the mean over (f_w, f_l, f_p) of the
# per-voxel RMSE vs the phantom's stored ground truth over ALL gt-labelled fat voxels in the valid
# z window (erode 0 — the boundary-inclusive case; the erode-8 interior is recorded alongside).
# The fair model-class comparison is best-vs-best; the shipped Huber λ = [tv].lambda is evaluated
# too, as the deployed baseline. λ is NOT portable between penalties: flat-region Huber coupling
# saturates at λ/ε (= 303 for the shipped card), so the L2 grid lives ~ε⁻¹ above the Huber one.
#
# Iterations: Huber runs at the deployment count (the model card's [tv].iters — what ships is what
# is scored). L2's constant coupling makes the sweep a plain Jacobi solve of a linear system, for
# which 25 sweeps is loose — it runs at L2_ITERS and the final-sweep max |Δf| (TV_DMAX) is recorded
# per configuration as the convergence evidence.
import CairoMakie as CM
using Statistics: mean
using Printf: @printf
include(joinpath(@__DIR__, "pcat_common.jl"))

const D = pcat_load(get(ENV, "PCAT_ACQ", "pcat_acq_shell.jls"))
const MODEL = pcat_model()
const L2_ITERS = 200
const IT2 = 400                           # second-order families: damped Jacobi is slower still
const ERODE_REF = 8                       # the canonical interior mask, recorded alongside

m3 = pcat_label_grid(D)
ZR, plateau = pcat_valid_z(D, m3; trim = 1)
lab = m3[:,:,ZR]; H70 = Float64.(D.hu_lo[:,:,ZR]); H150 = Float64.(D.hu_hi[:,:,ZR])
@info "valid z $ZR (myocardium plateau $(round(plateau, digits=1)) HU), threads = $(Threads.nthreads())"

# Truth per voxel from the acquisition's own gt dict — every label with a stored composition.
TW = fill(NaN, size(lab)); TL = fill(NaN, size(lab)); TP = fill(NaN, size(lab))
for c in CartesianIndices(lab)
    f = get(D.gt, Int(lab[c]), nothing)
    f === nothing && continue
    TW[c], TL[c], TP[c] = f
end
const HAS_GT = .!isnan.(TW)
const IN8 = pcat_fat_erode(lab, ERODE_REF).mask
@printf("gt-labelled fat voxels: %d (erode 0), %d inside erode %d\n",
        count(HAS_GT), count(HAS_GT .& IN8), ERODE_REF)

function score(pen, λv, itv)
    wlp_tv_reset_dmax!()
    FW, FL, FP = pcat_decode(H70, H150, MODEL; λ = λv, iters = itv, penalty = pen)
    dmax = TV_DMAX[]
    r(mask, T, F) = sqrt(mean(abs2, F[mask] .- T[mask]))
    m0 = HAS_GT .& .!isnan.(FW)
    m8 = m0 .& IN8
    row = (penalty = pen, lambda = λv, iters = itv, dmax = dmax,
           rmse_w0 = r(m0,TW,FW), rmse_l0 = r(m0,TL,FL), rmse_p0 = r(m0,TP,FP),
           rmse_w8 = r(m8,TW,FW), rmse_l8 = r(m8,TL,FL), rmse_p8 = r(m8,TP,FP),
           n0 = count(m0), n8 = count(m8))
    obj = (row.rmse_w0 + row.rmse_l0 + row.rmse_p0) / 3
    @printf("  %-6s λ=%10.3f  obj %7.4f  RMSE0 w/l/p %6.4f/%6.4f/%6.4f  RMSE8 %6.4f/%6.4f/%6.4f  dmax %.2e\n",
            pen, λv, obj, row.rmse_w0, row.rmse_l0, row.rmse_p0,
            row.rmse_w8, row.rmse_l8, row.rmse_p8, dmax)
    (row = row, obj = obj)
end

rows = NamedTuple[]; objs = Dict{Tuple{Symbol,Float64},Float64}()
function sweep!(pen, logλs, itv)
    done = Set(l for ((p, l), _) in objs if p === pen)
    for lg in logλs
        λv = round(10.0^lg, sigdigits = 4)
        λv in done && continue
        s = score(pen, λv, itv)
        push!(rows, s.row); objs[(pen, λv)] = s.obj; push!(done, λv)
    end
    argmin_λ = argmin(Dict(l => o for ((p, l), o) in objs if p === pen))
end

const SHIPPED = Float64(MODEL["tv"]["lambda"])
const HUB_IT = Int(MODEL["tv"]["iters"])

# Four families. First order: :huber (deployment iters — what ships is what is scored) and :l2
# (constant weight — exact linear system). Second order (:tv2 = Huber on second differences,
# piecewise-affine prior; :l2_2nd = thin-plate-like quadratic): the null space contains linear
# ramps, so heavy smoothing does not shrink the true radial gradient — the property first-order
# penalties cannot have.
const FAMS = ((pen = :huber,  grid = collect(-0.5:0.25:2.5), iters = HUB_IT),
              (pen = :l2,     grid = collect(0.0:0.5:4.0),   iters = L2_ITERS),
              (pen = :tv2,    grid = collect(0.0:0.5:4.0),   iters = IT2),
              (pen = :l2_2nd, grid = collect(0.0:0.5:4.0),   iters = IT2))

println("\ncoarse + refinement passes (huber iters = $HUB_IT, l2 = $L2_ITERS, second order = $IT2):")
sweep!(:huber, [log10(SHIPPED)], HUB_IT)                    # the deployed baseline, always scored
best = Dict{Symbol, Float64}()
for f in FAMS
    b = sweep!(f.pen, f.grid, f.iters)
    best[f.pen] = sweep!(f.pen, collect(log10(b) - 0.375:0.125:log10(b) + 0.375), f.iters)
end

println("\n", "="^100)
@printf("shipped huber λ = %.2f (obj %.4f)\n", SHIPPED, objs[(:huber, round(SHIPPED, sigdigits = 4))])
for f in FAMS
    b = best[f.pen]
    @printf("oracle %-7s λ = %10.3f  (obj %.4f)\n", f.pen, b, objs[(f.pen, b)])
end

open(joinpath(OUT, "pcat_penalty_sweep.csv"), "w") do io
    println(io, "penalty,lambda,iters,dmax,rmse_w_e0,rmse_l_e0,rmse_p_e0,rmse_w_e8,rmse_l_e8,rmse_p_e8,n_e0,n_e8")
    for r in sort(rows; by = r -> (string(r.penalty), r.lambda))
        println(io, "$(r.penalty),$(r.lambda),$(r.iters),$(r.dmax),$(r.rmse_w0),$(r.rmse_l0)," *
                    "$(r.rmse_p0),$(r.rmse_w8),$(r.rmse_l8),$(r.rmse_p8),$(r.n0),$(r.n8)")
    end
end
println("csv -> ", joinpath(OUT, "pcat_penalty_sweep.csv"))

fig = CM.Figure(size = (1500, 460))
COLP = Dict(:huber => CM.RGBf(.20, .45, .80), :l2 => CM.RGBf(.90, .60, .10),
            :tv2 => CM.RGBf(.20, .60, .30), :l2_2nd => CM.RGBf(.55, .30, .70))
for (col, (s0, s8, nm)) in enumerate(((:rmse_w0, :rmse_w8, "Water"),
                                      (:rmse_l0, :rmse_l8, "Lipid"),
                                      (:rmse_p0, :rmse_p8, "Protein")))
    ax = CM.Axis(fig[1, col]; title = nm, titlesize = 16, xscale = log10,
        xlabel = "λ", ylabel = col == 1 ? "per-voxel RMSE vs ground truth (fraction)" : "")
    for f in FAMS
        rr = sort([r for r in rows if r.penalty === f.pen]; by = r -> r.lambda)
        CM.scatterlines!(ax, [r.lambda for r in rr], [r[s0] for r in rr];
                         color = COLP[f.pen], markersize = 7, label = "$(f.pen) — erode 0")
        CM.scatterlines!(ax, [r.lambda for r in rr], [r[s8] for r in rr];
                         color = COLP[f.pen], markersize = 7, linestyle = :dash,
                         label = "$(f.pen) — erode $ERODE_REF")
    end
    CM.vlines!(ax, [SHIPPED]; color = :gray55, linestyle = :dot)
    col == 3 && CM.axislegend(ax; position = :rt, framevisible = false, labelsize = 9)
end
CM.Label(fig[0, :], "penalty-class λ sweep — per-voxel RMSE vs phantom truth over gt-labelled fat, " *
    "valid z; first order (huber $HUB_IT / l2 $L2_ITERS iters) vs second order (tv2, l2_2nd — " *
    "piecewise-affine prior, $IT2 damped-Jacobi iters); dotted line = shipped λ";
    fontsize = 15, font = :bold)
CM.save(joinpath(OUT, "pcat_penalty_sweep.png"), fig; px_per_unit = 2)
println("figure -> ", joinpath(OUT, "pcat_penalty_sweep.png"))
