# Shu's challenge: why not just use the THEORETICAL endpoints and the analytic inverse,
# instead of the 18 rod-fitted poly2 coefficients?
# Settle it on the cached ROI means -- pool-then-decode, identical inputs, three decoders:
#   A  poly2            18 rod-fitted coefficients (ships)
#   B  analytic G^-1    theoretical endpoints only, 6 numbers, ZERO fitting
#   C  analytic G^-1 + constant HU offset (bias_hu, 2 more numbers)
#   D  analytic G^-1 + affine HU correction fitted on the 52 calibration rods (4 numbers/channel)
# No sim: everything comes from the .jls caches the notebook already wrote.
using Serialization, Statistics, LinearAlgebra, Printf, TOML

const REPO = "/Users/shunie/Developer/wlp-decomposition"
M = TOML.parsefile(joinpath(REPO, "wlp_model_70_150.toml"))
PW = Tuple(Float64.(M["endpoints_hu"]["water"]))
PL = Tuple(Float64.(M["endpoints_hu"]["lipid"]))
PP = Tuple(Float64.(M["endpoints_hu"]["protein"]))
cw = Float64.(M["poly2"]["cw"]); cl = Float64.(M["poly2"]["cl"]); cp = Float64.(M["poly2"]["cp"])
BIAS = Tuple(Float64.(M["noise"]["bias_hu"]))
G = [PL[1]-PW[1]  PP[1]-PW[1]; PL[2]-PW[2]  PP[2]-PW[2]]
@printf("cond(G) = %.2f   bias_hu = (%.2f, %.2f)\n", cond(G), BIAS...)

poly2(hl,hh) = [1.0,hl,hh,hl^2,hh^2,hl*hh]
surf(c,hl,hh) = dot(c,poly2(hl,hh))
dec_poly2(a,b) = (x=surf(cw,a,b); y=surf(cl,a,b); z=surf(cp,a,b); s=x+y+z; (x/s,y/s,z/s))
function dec_analytic(a, b; off=(0.0,0.0), gain=(1.0,1.0))
    θ = G \ [ (a-off[1])/gain[1] - PW[1], (b-off[2])/gain[2] - PW[2] ]
    (1-θ[1]-θ[2], θ[1], θ[2])
end

# ── data: 52 calibration rods + the 129 physiological held-out ROIs ──────────────
Dm = deserialize(joinpath(REPO,"data","wlp_sim_cache_70_150.jls"))
Dp = deserialize(joinpath(REPO,"data","wlp_phys_cache_70_150.jls"))
cal  = Dm.calrois
phys = vcat(Dp.pcircrois, Dp.psectrois)
@printf("calibration rods = %d,  physiological held-out ROIs = %d\n\n", length(cal), length(phys))

# ── D: affine HU correction (recon = gain*theory + off), fitted on the 52 rods ───
# theory HU of a known mixture is exactly f_l*p_l + f_p*p_p (water-referenced, volume-additive)
theo_lo(r) = r.fl*PL[1] + r.fp*PP[1]
theo_hi(r) = r.fl*PL[2] + r.fp*PP[2]
fit_affine(xs, ys) = (X = hcat(xs, ones(length(xs))); c = X \ ys; (gain=c[1], off=c[2]))
aff_lo = fit_affine([theo_lo(r) for r in cal], [r.m_lo for r in cal])
aff_hi = fit_affine([theo_hi(r) for r in cal], [r.m_hi for r in cal])
@printf("affine recon-vs-theory on the 52 rods:  low  gain %.4f  off %+.2f HU\n", aff_lo.gain, aff_lo.off)
@printf("                                        high gain %.4f  off %+.2f HU\n\n", aff_hi.gain, aff_hi.off)
# plain mean residual, for the constant-offset variant
mres_lo = mean(r.m_lo - theo_lo(r) for r in cal)
mres_hi = mean(r.m_hi - theo_hi(r) for r in cal)
@printf("mean recon-theory residual on rods: %+.2f / %+.2f HU  (stored bias_hu %+.2f / %+.2f)\n\n",
        mres_lo, mres_hi, BIAS...)

metrics(t,p) = (rmse=sqrt(mean((p.-t).^2)), bias=mean(p.-t),
                ccc=(mt=mean(t);mp=mean(p);st2=mean((t.-mt).^2);sp2=mean((p.-mp).^2);
                     stp=mean((t.-mt).*(p.-mp)); 2stp/(st2+sp2+(mt-mp)^2)))

# ── E: only TWO anchors, the ones a patient actually provides ───────────────────
# Emulates the patient case: the most water-like and the most lipid-like rod stand in for
# "vendor water calibration" and "subcutaneous fat ROI". Two points per channel fix gain+offset
# exactly -- which is algebraically the same as re-measuring p_w and p_l and keeping p_p theoretical.
iw = argmax([r.fw for r in cal]); il = argmax([r.fl for r in cal])
@printf("2-anchor rods: water-like f_w=%.3f, lipid-like f_l=%.3f\n", cal[iw].fw, cal[il].fl)
two_pt(x1,y1,x2,y2) = (g=(y2-y1)/(x2-x1); (gain=g, off=y1-g*x1))
e_lo = two_pt(theo_lo(cal[iw]), cal[iw].m_lo, theo_lo(cal[il]), cal[il].m_lo)
e_hi = two_pt(theo_hi(cal[iw]), cal[iw].m_hi, theo_hi(cal[il]), cal[il].m_hi)
@printf("2-anchor affine:  low gain %.4f off %+.2f   high gain %.4f off %+.2f\n\n",
        e_lo.gain, e_lo.off, e_hi.gain, e_hi.off)

# ── F: three anchors -- add one PROTEIN-bearing known point to E's two ───────────
ip = argmax([r.fp for r in cal])
sub = [iw, il, ip]
@printf("3rd anchor rod: f_p=%.3f (f_w=%.3f f_l=%.3f)\n", cal[ip].fp, cal[ip].fw, cal[ip].fl)
f_lo = fit_affine([theo_lo(cal[i]) for i in sub], [cal[i].m_lo for i in sub])
f_hi = fit_affine([theo_hi(cal[i]) for i in sub], [cal[i].m_hi for i in sub])
@printf("3-anchor affine:  low gain %.4f off %+.2f   high gain %.4f off %+.2f\n\n",
        f_lo.gain, f_lo.off, f_hi.gain, f_hi.off)

DECODERS = (
  ("A  poly2 (18 fitted)",              (a,b)->dec_poly2(a,b)),
  ("B  analytic, theoretical only",     (a,b)->dec_analytic(a,b)),
  ("C  analytic + bias_hu offset",      (a,b)->dec_analytic(a,b; off=BIAS)),
  ("D  analytic + affine (52 rods)",    (a,b)->dec_analytic(a,b; off=(aff_lo.off,aff_hi.off),
                                                              gain=(aff_lo.gain,aff_hi.gain))),
  ("E  analytic + affine (2 anchors)",  (a,b)->dec_analytic(a,b; off=(e_lo.off,e_hi.off),
                                                              gain=(e_lo.gain,e_hi.gain))),
  ("F  analytic + affine (3 anchors)",  (a,b)->dec_analytic(a,b; off=(f_lo.off,f_hi.off),
                                                              gain=(f_lo.gain,f_hi.gain))),
)

for (setname, rois) in (("PHYSIOLOGICAL held-out (n=129)", phys), ("calibration rods (n=52)", cal))
    println("="^92); println(setname); println("="^92)
    @printf("%-34s %-24s %-24s %-24s\n", "", "f_w  RMSE / bias", "f_l  RMSE / bias", "f_p  RMSE / bias")
    t = (getfield.(rois,:fw), getfield.(rois,:fl), getfield.(rois,:fp))
    for (nm, dec) in DECODERS
        d = [dec(r.m_lo, r.m_hi) for r in rois]
        p = (getindex.(d,1), getindex.(d,2), getindex.(d,3))
        m = ntuple(c->metrics(t[c], p[c]), 3)
        @printf("%-34s", nm)
        for c in 1:3; @printf(" %8.4f /%+8.4f    ", m[c].rmse, m[c].bias); end
        println()
    end
    println()
end

# ── how big is the f_p signal we are trying to measure, on this set? ─────────────
@printf("physiological true f_p: mean %.4f, sd %.4f, range [%.4f, %.4f]\n",
        mean(getfield.(phys,:fp)), std(getfield.(phys,:fp)),
        minimum(getfield.(phys,:fp)), maximum(getfield.(phys,:fp)))

# ── sensitivity: what does a delta in the PROTEIN endpoint actually cost? ────────
# m = f_l*p_l + f_p*p_p  =>  perturbing p_p by delta shifts fractions by -f_p * G^-1 * delta
println("\nendpoint-error sensitivity  (d[f_l; f_p] = -f_p * G^-1 * delta)")
for pct in (5.0, 10.0, 20.0)
    δ = (pct/100) .* [PP[1], PP[2]]
    s = G \ δ
    for fp_true in (0.03, 0.15)
        @printf("  p_p off by %4.1f%% (%.0f, %.0f HU), true f_p %.2f  ->  df_l %+.5f  df_p %+.5f\n",
                pct, δ[1], δ[2], fp_true, -fp_true*s[1], -fp_true*s[2])
    end
end
# and the same for a DATA-side offset, which no endpoint choice can fix
println("\ndata-side offset sensitivity  (d[f_l; f_p] = G^-1 * dm)  -- independent of f_p")
for dm in ([-2.26, 0.51], [-1.0, 0.0], [0.0, 1.0], [-5.0, 0.0])
    s = G \ dm
    @printf("  dm = (%+5.2f, %+5.2f) HU  ->  df_l %+.4f   df_p %+.4f\n", dm[1], dm[2], s[1], s[2])
end
