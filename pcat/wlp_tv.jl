# The second half of the delivered WLP reader: noise-weighted coupled Huber-TV on (f_l, f_p).
#
# From wlp_model_70_150.toml [tv]:
#   form   = "coupled Huber-TV on (f_l,f_p); den = w + Σ_nbr λ/max(‖∇f‖,eps), w = 1/σ_f²"
#   iters  = 25, eps = 0.04, simplex = "once"
#
# poly2 alone is a per-voxel map with no spatial term, so it passes CT noise straight through and
# amplifies it — the decoded map is speckle. The TV stage is what makes it a reader.
#
# Two things the model card is explicit about and this honours:
#   * lambda is NOT a fixed number: the card's [tv.lambda_model] evaluates λ per voxel at the raw
#     decode (`wlp_lambda_map`), and even its coefficients are chain-specific — refit on a phantom
#     for a new scanner/dose. Never hardcode a λ.
#   * the simplex projection runs ONCE on the result, never per sweep — per-sweep rectification
#     is a Jensen bias on any region mean drawn from the map.

using Statistics: mean

"""Per-voxel sigma on (f_w, f_l, f_p), propagated from the HU noise model through the poly2
Jacobian (evaluated numerically at each voxel's own HU pair)."""
function wlp_sigma_f(hlo, hhi, model, decode)
    sq_lo = Float64.(model["noise"]["sigma_quad_low"])
    sq_hi = Float64.(model["noise"]["sigma_quad_high"])
    ρ = Float64(model["noise"]["rho"])
    σlo = abs(sq_lo[1] * hlo^2 + sq_lo[2] * hlo + sq_lo[3])
    σhi = abs(sq_hi[1] * hhi^2 + sq_hi[2] * hhi + sq_hi[3])
    δ = 0.5
    f0 = decode(hlo, hhi)
    dl = (decode(hlo + δ, hhi) .- decode(hlo - δ, hhi)) ./ (2δ)   # ∂f/∂h_lo
    dh = (decode(hlo, hhi + δ) .- decode(hlo, hhi - δ)) ./ (2δ)   # ∂f/∂h_hi
    # var(f) = J Σ Jᵀ, with Σ = [[σlo², ρσloσhi], [ρσloσhi, σhi²]]
    v = ntuple(k -> dl[k]^2 * σlo^2 + dh[k]^2 * σhi^2 + 2ρ * σlo * σhi * dl[k] * dh[k], 3)
    (f0, map(x -> sqrt(max(x, 1e-12)), v))
end

"""Penalty family for the smoothness term, from `PCAT_TV_PENALTY` (read at call time — the
pcat_common.jl contract forbids include-time ENV). The half-quadratic neighbour weight is
c = λ·φ′(g)/g: Huber φ gives c = λ/max(g,ε) (edge-preserving, the delivered reader); quadratic φ
gives the CONSTANT c = λ, which turns the same sweep into an exact Jacobi solve of the linear
system (W + λL)f = W·f₀ and drops the channel coupling. λ is NOT portable between families —
flat-region Huber saturates at λ/ε, so a comparable L2 needs λ ~ O(λ_huber/ε)."""
function wlp_tv_penalty()
    p = Symbol(get(ENV, "PCAT_TV_PENALTY", "huber"))
    p in (:huber, :l2) || error("PCAT_TV_PENALTY must be 'huber' or 'l2', got '$p'")
    p
end

# Convergence diagnostic: max |Δf| over the FINAL sweep, accumulated across calls (one call per
# slice). Reset before a decode, read after — 25 Jacobi sweeps is exact enough for Huber's
# saturating weights but a loose solve for L2's linear system, and this is what says which.
const TV_DMAX = Ref(0.0)
const TV_DMAX_LOCK = ReentrantLock()
wlp_tv_reset_dmax!() = (TV_DMAX[] = 0.0)

"""λ(f̂) map from the model card's `[tv.lambda_model]`: log₁₀λ affine in (f_l, f_p), evaluated at
the raw decode clamped onto the simplex, log₁₀ clamped to the fitted range. Falls back to the
scalar `[tv.lambda]` (the pre-model behaviour) when the card predates the model.
`PCAT_TV_LAMBDA` overrides everything — the variant knob for penalty/λ experiments."""
function wlp_lambda_map(model, fl0, fp0, valid)
    haskey(ENV, "PCAT_TV_LAMBDA") && return parse(Float64, ENV["PCAT_TV_LAMBDA"])
    tv = model["tv"]
    haskey(tv, "lambda_model") || return Float64(tv["lambda"])
    lm = tv["lambda_model"]
    # The card decides, not the caller: the surface loses on a held-out geometry at the very
    # quantity it was fitted on, so it is carried but off by default (`verdict` says why).
    get(lm, "default", false) || return Float64(tv["lambda"])
    c = Float64.(tv["lambda_model"]["coeff"])
    lo, hi = Float64.(tv["lambda_model"]["log10_clamp"])
    lam = zeros(Float64, size(fl0))
    for i in eachindex(fl0)
        valid[i] || continue
        l = clamp(fl0[i], 0.0, 1.0); p = clamp(fp0[i], 0.0, 1.0 - l)
        lam[i] = 10.0^clamp(c[1] + c[2] * l + c[3] * p, lo, hi)
    end
    lam
end

"""Noise-weighted coupled Huber-TV on (f_l, f_p), 4-neighbour, in-plane per slice.

`fl0`/`fp0` are the poly2 estimates, `wl`/`wp` the per-voxel weights 1/σ_f². `valid` marks
decodable voxels. `λ` is a scalar or a per-voxel matrix (`wlp_lambda_map`). Returns the
smoothed (f_l, f_p); f_w follows from the simplex closure. `penalty` selects the smoothness
family (`wlp_tv_penalty`); `PCAT_TV_ITERS` overrides `iters` at runtime.
"""
function wlp_tv!(fl0, fp0, wl, wp, valid; λ, iters = 25, eps = 0.04,
                 penalty::Symbol = wlp_tv_penalty())
    iters = parse(Int, get(ENV, "PCAT_TV_ITERS", string(iters)))
    fl = copy(fl0); fp = copy(fp0)
    n, m = size(fl)
    nl = similar(fl); np = similar(fp)
    l2 = penalty === :l2
    dm = 0.0
    for it in 1:iters
        copyto!(nl, fl); copyto!(np, fp)
        last = it == iters
        @inbounds for j in 2:m-1, i in 2:n-1
            valid[i, j] || continue
            lam = λ isa AbstractArray ? Float64(λ[i, j]) : Float64(λ)
            numl = wl[i, j] * fl0[i, j]; nump = wp[i, j] * fp0[i, j]
            denl = wl[i, j];             denp = wp[i, j]
            for (di, dj) in ((-1, 0), (1, 0), (0, -1), (0, 1))
                ii, jj = i + di, j + dj
                valid[ii, jj] || continue
                # coupled gradient magnitude over BOTH fractions — this is what makes the
                # edge decision shared, so f_l and f_p keep a consistent boundary. The L2
                # branch has no edge decision, so g drops out and the channels decouple.
                c = if l2
                    lam
                else
                    g = sqrt((fl[i, j] - fl[ii, jj])^2 + (fp[i, j] - fp[ii, jj])^2)
                    lam / max(g, eps)
                end
                numl += c * fl[ii, jj]; denl += c
                nump += c * fp[ii, jj]; denp += c
            end
            v1 = numl / denl; v2 = nump / denp
            last && (dm = max(dm, abs(v1 - fl[i, j]), abs(v2 - fp[i, j])))
            nl[i, j] = v1
            np[i, j] = v2
        end
        copyto!(fl, nl); copyto!(fp, np)
    end
    lock(TV_DMAX_LOCK) do
        TV_DMAX[] = max(TV_DMAX[], dm)
    end
    (fl, fp)
end

"""Simplex projection, applied ONCE (never inside the sweep) — the notebook's `smp`, exactly:
clamp (f_l, f_p) to ≥0, renormalize only if f_l+f_p > 1, f_w by closure. Every fraction lands
in [0,1] and they sum to 1. (The old signature took f_w too, then renormalized all three — a
bad f_w silently rescaled the reported f_l/f_p, and it disagreed with the notebook's numbers.)"""
function wlp_simplex(fl, fp)
    l = max(fl, 0.0); p = max(fp, 0.0)
    s = l + p
    s > 1.0 && (l /= s; p /= s)
    (max(1.0 - l - p, 0.0), l, p)   # max: the renormalized closure lands at -1e-17, not 0
end
