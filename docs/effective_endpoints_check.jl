# First-principles reading of what poly2 is actually doing.
# An endpoint is a spectrum average  p = int h(E) mu(E) dE ; the real h(E) is not monoenergetic,
# so the EFFECTIVE endpoints on this chain are not the NIST ones. If that is the whole story, then
#   m = f_l*q_l + f_p*q_p   (q = effective endpoints, fitted from the rods, 4 numbers)
# and the decode is just Q^-1 m -- no gain, no offset, no quadratic surface.
# Test: fit q from the 52 calibration rods, compare Q^-1 with poly2's LINEAR part, and score both.
using Serialization, Statistics, LinearAlgebra, Printf, TOML
const REPO = "/Users/shunie/Developer/wlp-decomposition"
M  = TOML.parsefile(joinpath(REPO,"wlp_model_70_150.toml"))
PL = Float64.(M["endpoints_hu"]["lipid"]); PP = Float64.(M["endpoints_hu"]["protein"])
cw = Float64.(M["poly2"]["cw"]); cl = Float64.(M["poly2"]["cl"]); cp = Float64.(M["poly2"]["cp"])
cal  = deserialize(joinpath(REPO,"data","wlp_sim_cache_70_150.jls")).calrois
Dp   = deserialize(joinpath(REPO,"data","wlp_phys_cache_70_150.jls"))
phys = vcat(Dp.pcircrois, Dp.psectrois)

G = [PL[1] PP[1]; PL[2] PP[2]]                      # theoretical
# fit the EFFECTIVE endpoints: m_c = f_l*q_l[c] + f_p*q_p[c], no intercept (water is 0 by definition)
X = hcat([r.fl for r in cal], [r.fp for r in cal])
q_lo = X \ [r.m_lo for r in cal];  q_hi = X \ [r.m_hi for r in cal]
Q = [q_lo[1] q_lo[2]; q_hi[1] q_hi[2]]
@printf("theoretical endpoints   lipid (%8.2f, %8.2f)   protein (%8.2f, %8.2f)  cond %.2f\n",
        PL[1], PL[2], PP[1], PP[2], cond(G))
@printf("EFFECTIVE  endpoints    lipid (%8.2f, %8.2f)   protein (%8.2f, %8.2f)  cond %.2f\n",
        Q[1,1], Q[2,1], Q[1,2], Q[2,2], cond(Q))
@printf("shift                   lipid (%+8.2f, %+8.2f)   protein (%+8.2f, %+8.2f)  HU\n\n",
        Q[1,1]-PL[1], Q[2,1]-PL[2], Q[1,2]-PP[1], Q[2,2]-PP[2])

println("does Q^-1 explain poly2's linear part?")
Gi = inv(G); Qi = inv(Q)
for (nm, c, row) in (("f_l", cl, 1), ("f_p", cp, 2))
    @printf("  %s  poly2 (%+.5f, %+.5f)   theoretical G^-1 (%+.5f, %+.5f)   EFFECTIVE Q^-1 (%+.5f, %+.5f)\n",
            nm, c[2], c[3], Gi[row,1], Gi[row,2], Qi[row,1], Qi[row,2])
end

metrics(t,p) = (rmse=sqrt(mean((p.-t).^2)), bias=mean(p.-t))
dec_poly2(a,b) = (φ=[1.0,a,b,a^2,b^2,a*b]; x=dot(cw,φ); y=dot(cl,φ); z=dot(cp,φ); s=x+y+z; (x/s,y/s,z/s))
dec_G(a,b) = (θ = G \ [a,b]; (1-θ[1]-θ[2], θ[1], θ[2]))
dec_Q(a,b) = (θ = Q \ [a,b]; (1-θ[1]-θ[2], θ[1], θ[2]))

println("\n129 physiological held-out ROIs, pool-then-decode")
@printf("%-38s %-20s %-20s %-20s\n","", "f_w RMSE / bias","f_l RMSE / bias","f_p RMSE / bias")
for (nm,d) in (("poly2  (18 numbers)", dec_poly2),
               ("G^-1   theoretical endpoints (0)", dec_G),
               ("Q^-1   EFFECTIVE endpoints (4)", dec_Q))
    dd = [d(r.m_lo, r.m_hi) for r in phys]
    @printf("%-38s", nm)
    for c in 1:3
        m = metrics(getfield.(phys, (:fw,:fl,:fp)[c]), getindex.(dd,c))
        @printf(" %7.4f /%+7.4f   ", m.rmse, m.bias)
    end
    println()
end
