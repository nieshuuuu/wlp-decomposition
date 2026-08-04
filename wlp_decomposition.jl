### A Pluto.jl notebook ###
# v0.1.0

using Markdown
using InteractiveUtils

# ╔═╡ aaaa0001-0000-4000-8000-000000000001
begin
    import Pkg
    Pkg.activate(@__DIR__)
end

# ╔═╡ aaaa0004-0000-4000-8000-000000000004
begin
    import BasisSimulator as BS
    import Metal
    import CairoMakie as CM
    using Unitful, LinearAlgebra, Statistics, Random, DelimitedFiles, Printf, Serialization
    to_gpu(x) = Metal.functional() ? Metal.MtlArray(x) : x
    const DATA = joinpath(@__DIR__, "data")
    const ASSET = joinpath(@__DIR__, "assets")
    safe_save(p, f; pu=1.4) = CM.save(p, f; px_per_unit=pu)   # figures ≤1520 wide ⇒ ≤2130 px; keep ≤2000 side
    md"imports · GPU backend (Metal, CPU fallback) · `safe_save`"
end

# ╔═╡ aaaa0002-0000-4000-8000-000000000002
md"""
# Water–Lipid–Protein Material Decomposition on a QRM-Thorax — a pure-physics study

Recover the **volumetric fractions** ``(f_w, f_l, f_p)`` of water/lipid/protein mixtures from dual-energy CT
on a **stadium QRM-thorax phantom** (two lungs split by a mediastinal muscle column,
ribs, spine, and a heart cavity holding the material inserts). Everything is inline (the only data file is the
Woodard adipose table, inlined and used to draw the physiological test compositions): mix materials by volume fraction, simulate 80/140-kVp DECT with
[BasisSimulator.jl](https://github.com/MolloiLab/BasisSimulator.jl) **(v0.8.0, `:dd_fast`)**, synthesize VMI at
**70 and 150 keV** (the `WLP_PAIR` knob; 150 keV is a clinically standard VMI), and invert.

**Two complementary products.**
1. A **quadratic calibration surface** ``f=\mathrm{poly}_2(\mathrm{HU}_{70},\mathrm{HU}_{150})`` for per-voxel
   point accuracy, delivered as a **boundary-agnostic** map (per-voxel decode + σ_f-weighted edge-preserving
   Huber-TV — never the ground-truth boundary, which real fat doesn't give you).
2. An **integrated-HU** (mass-conservation) estimator for the PVE-robust *total* lipid: a normalized recon PSF
   conserves the integral, so integrating an **affine** decode of the linearly-mixing HU over a generous region
   with a **local muscle background** recovers the lipid that partial volume spreads past the visible edge — the
   quantity the object-extent measure under-reports for small fat.

**Validation:** calibrate on packed circular inserts; test on **held-out circular + sector** geometry under **two
composition distributions on identical geometry** — a *physiological* set from the Woodard adipose data
(the deployment-relevant headline) and a *spanning* set covering the whole W/L/P triangle (a stress test whose
CCC is spread-inflated).

!!! warning "Requires BasisSimulator v0.8.0 (`:dd_fast`) and a wide, bowtie-free scan geometry"
    The recon must be quantitative (pure lipid −204 vs theoretical −213, <5%). The 350 mm fat ring also needs a
    **wide detector (1300 cols ≈ 415 mm scan FOV) and `bowtie=:none`** or the ring truncates/fades; and **984
    views** to suppress aliasing. Validate the sim against pure-material HU before trusting any decode.
"""

# ╔═╡ aaaa0003-0000-4000-8000-000000000003
md"## 1 · Setup"

# ╔═╡ aaaa0005-0000-4000-8000-000000000005
md"## 2 · Materials & theoretical endpoints"

# ╔═╡ aaaa0006-0000-4000-8000-000000000006
begin
    const PROTEIN = BS.XA.Material("protein_WW1986", 0.0, 0.0u"eV", 1.35u"g/cm^3",
        Dict{Int,Float64}(1=>0.066, 6=>0.534, 7=>0.170, 8=>0.220, 16=>0.010))   # Woodard & White 1986
    const WATER = BS.XA.Materials.basis_water; const LIPID = BS.XA.Materials.basis_lipid
    ρval(m) = BS.XA.val(m.density); const ΡW, ΡL, ΡP = ρval(WATER), ρval(LIPID), ρval(PROTEIN)
    function wlp_material(fw, fl, fp; name="wlp")
        ρ = fw*ΡW + fl*ΡL + fp*ΡP; mf = (fw*ΡW/ρ, fl*ΡL/ρ, fp*ΡP/ρ); comp = Dict{Int,Float64}()
        for (m,wm) in ((WATER,mf[1]),(LIPID,mf[2]),(PROTEIN,mf[3])), (Z,f) in m.composition
            comp[Z] = get(comp,Z,0.0) + wm*f
        end
        BS.XA.Material(name, 0.0, 0.0u"eV", ρ*u"g/cm^3", comp)
    end
    theo_hu(mat, E) = (μw = BS.compute_μ_at_energy(WATER, E); 1000.0*(BS.compute_μ_at_energy(mat, E) - μw)/μw)
    mix_hu(fw, fl, fp, E) = theo_hu(wlp_material(fw,fl,fp), E)
    const WLP_PAIR = (70.0, 150.0)        # ← the keV pair knob (this branch tests 70/150; main uses 40/70)
    const ELO, EHI = WLP_PAIR             # low / high energy of the pair
    const PL = (theo_hu(LIPID,ELO), theo_hu(LIPID,EHI)); const PP = (theo_hu(PROTEIN,ELO), theo_hu(PROTEIN,EHI)); const PW = (0.0, 0.0)
    # md-macro interpolation breaks on repeated `=$` adjacency — interpolate pre-formatted strings
    pl_str = string(round.(Int, PL)); pp_str = string(round.(Int, PP))
    md"Endpoints (theoretical HU): water = (0,0), lipid = $pl_str, protein = $pp_str."
end

# ╔═╡ aaaa0007-0000-4000-8000-000000000007
md"## 3 · Composition generation"

# ╔═╡ aaaa0008-0000-4000-8000-000000000008
begin
    const ADI = ("healthy","obese","reduced","comparison","unspecified")
    mass_to_vol(w,l,p) = (v=(w/ΡW,l/ΡL,p/ΡP); s=sum(v); v./s)
    # Adipose composition vs lipid fraction, digitized from Woodard & White (1986) Fig. 1
    # (Br J Radiol 59:1209-1219), which compiles Mitchell 1945, Forbes 1953/1956,
    # Entenman 1958, Pawan & Clode 1960, Thomas 1962, Morse & Soeldner 1963, Baker 1969.
    # Inlined so this notebook is standalone. Provenance: paper = table value, figure = digitized point.
    const ADIPOSE_CSV = """
    component,study,source,lipid_pct,component_pct,provenance,state
    water,1,Mitchell et al. 1945,42.44,50.09,paper,healthy
    water,9,Woodard 1986,52.9,25.7,figure,healthy
    water,8,Baker 1969,56.0,41.4,figure,healthy
    water,6,Thomas 1962,56.6,23.1,figure,comparison
    water,7,Morse & Soeldner 1963,56.6,28.8,figure,comparison
    water,4,Entenman et al. 1958,62.3,32.4,paper,reduced
    water,8,Baker 1969,64.9,30.6,figure,healthy
    water,8,Baker 1969,65.6,33.1,figure,healthy
    water,5,Pawan & Clode 1960,68.3,28.5,figure,comparison
    water,9,Woodard 1986,69.4,20.5,figure,healthy
    water,9,Woodard 1986,70.0,18.3,figure,healthy
    water,6,Thomas 1962,70.3,28.5,figure,comparison
    water,0,(unlabeled in FIG.1),71.4,26.0,figure,unspecified
    water,2,Forbes et al. 1953,71.57,23.02,paper,healthy
    water,0,(unlabeled in FIG.1),72.4,26.0,figure,unspecified
    water,0,(unlabeled in FIG.1),73.2,25.1,figure,unspecified
    water,7,Morse & Soeldner 1963,77.2,20.0,figure,comparison
    water,7,Morse & Soeldner 1963,78.1,19.6,figure,comparison
    water,8,Baker 1969,78.3,17.9,figure,healthy
    water,3,Forbes et al. 1956,78.35,16.76,paper,healthy
    water,4,Entenman et al. 1958,78.9,17.7,paper,reduced
    water,4,Entenman et al. 1958,79.2,18.0,paper,obese
    water,8,Baker 1969,79.4,18.1,figure,healthy
    water,9,Woodard 1986,80.0,10.7,figure,healthy
    water,9,Woodard 1986,80.05,9.25,figure,healthy
    water,9,Woodard 1986,80.25,8.75,figure,healthy
    water,4,Entenman et al. 1958,85.7,12.5,paper,obese
    water,8,Baker 1969,86.7,11.2,figure,healthy
    water,8,Baker 1969,87.6,10.3,figure,healthy
    water,8,Baker 1969,87.6,12.0,figure,healthy
    water,7,Morse & Soeldner 1963,88.6,9.5,figure,comparison
    protein,1,Mitchell et al. 1945,42.44,7.06,paper,healthy
    protein,8,Baker 1969,56.2,4.2,figure,healthy
    protein,6,Thomas 1962,56.3,6.9,figure,comparison
    protein,8,Baker 1969,64.7,4.3,figure,healthy
    protein,8,Baker 1969,65.5,3.4,figure,healthy
    protein,5,Pawan & Clode 1960,68.3,2.2,figure,comparison
    protein,6,Thomas 1962,70.0,8.2,figure,comparison
    protein,9,Woodard 1986,70.0,11.8,figure,healthy
    protein,9,Woodard 1986,70.0,10.5,figure,healthy
    protein,8,Baker 1969,71.5,2.35,figure,healthy
    protein,2,Forbes et al. 1953,71.57,5.85,paper,healthy
    protein,8,Baker 1969,72.5,1.4,figure,healthy
    protein,8,Baker 1969,72.7,2.55,figure,healthy
    protein,8,Baker 1969,77.0,0.5,figure,healthy
    protein,8,Baker 1969,78.2,1.65,figure,healthy
    protein,3,Forbes et al. 1956,78.35,6.75,paper,healthy
    protein,8,Baker 1969,79.2,1.85,figure,healthy
    protein,8,Baker 1969,86.65,0.62,figure,healthy
    protein,8,Baker 1969,87.35,0.5,figure,healthy
    protein,8,Baker 1969,87.55,1.5,figure,healthy
    ash,1,Mitchell et al. 1945,42.44,0.51,paper,healthy
    ash,9,Woodard 1986,52.7,0.17,figure,healthy
    ash,9,Woodard 1986,69.5,0.05,figure,healthy
    ash,9,Woodard 1986,70.2,0.12,figure,healthy
    ash,2,Forbes et al. 1953,71.57,0.2,paper,healthy
    ash,3,Forbes et al. 1956,78.35,0.95,paper,healthy
    ash,9,Woodard 1986,79.8,0.095,figure,healthy
    ash,9,Woodard 1986,79.85,0.225,figure,healthy
    """
    # ── the adipose data, COMPLETED — the single home of the generative parameters ───────────────
    # Woodard Fig. 1 tabulates lipid plus ONE component per row, so a study is completed by CLOSURE:
    # lipid+water ⇒ protein is the remainder, lipid+protein ⇒ water is. Validated on the 4 studies
    # that report both (closure − direct = +1.00, +0.55, −0.64, −2.81 mass %: unbiased, scatter ≈1.6 pp).
    # Ash (0.05–0.95 mass %) has no basis material ⇒ dropped, and the (w,l,p) triple renormalised.
    # Three things this fixes, all of which the row-level fit got wrong:
    #  (a) SELECTION — the protein share q=p/(100−l) is now fitted on all 43 completable studies, not
    #      only the 18 that print protein directly. Those are systematically low (q 0.129±0.099 vs
    #      0.206±0.166 by closure) and using them alone discarded 25 of 43 studies.
    #  (b) WEIGHTING — rows repeating one component inside a study are averaged first and the lipid
    #      KDE is built per STUDY, not per row: per-row weighting counted Woodard 1986 at lipid 70.0
    #      three times, and Forbes 1953/1956, Pawan & Clode 1960 and Baker 1969 twice or three times.
    #  (c) the lipid draw is REJECT-resampled into [50,99] by `draw_wlp`, never clamped — clamping is
    #      not truncation, it piles 1.6 % of the mass ON the two endpoints (a spike at f_l ≈ 0.52).
    # Consumed by BOTH `draw_wlp` and the generator-check figure, so the density drawn there is by
    # construction the density sampled here — accounting: 59 rows → 56 kept → 48 studies → 43 completable.
    function adipose_studies(csv=IOBuffer(ADIPOSE_CSV))
        raw=readdlm(csv,','; header=false); hdr=string.(raw[1,:]); rows=raw[2:end,:]
        ci(x)=findfirst(==(x),hdr); cc,cst,cso,cl,cp,cs=ci("component"),ci("study"),ci("source"),ci("lipid_pct"),ci("component_pct"),ci("state")
        keep(i)=string(rows[i,cs]) in ADI && Float64(rows[i,cl])≥50
        grp=Dict{Tuple{String,String,Float64},Dict{String,Vector{Float64}}}()
        for i in axes(rows,1); keep(i)||continue
            k=(string(rows[i,cst]),string(rows[i,cso]),Float64(rows[i,cl]))
            push!(get!(get!(grp,k,Dict{String,Vector{Float64}}()),string(rows[i,cc]),Float64[]),Float64(rows[i,cp])); end
        S=NamedTuple[]
        for (st,so,l) in sort!(collect(keys(grp)))                 # sorted ⇒ the draw stream is data, not hash order
            d=grp[(st,so,l)]; avg(c)=haskey(d,c) ? mean(d[c]) : nothing
            w,p,ash=avg("water"),avg("protein"),something(avg("ash"),0.0)
            (w===nothing && p===nothing) && continue               # lipid+ash only (5 Woodard groups) ⇒ w/p split unknown
            w===nothing && (w=100-l-p-ash); p===nothing && (p=100-l-w-ash)
            (w<0||p<0) && continue                                 # none, once repeated rows are averaged
            push!(S,(l=l,w=w,p=p,q=p/(100-l),direct=haskey(d,"protein"),vol=mass_to_vol(w,l,p))); end
        L=sort(unique(s.l for s in S)); z=[log(s.q/(1-s.q)) for s in S]   # exact lipid ties are figure-digitization ties
        (studies=S, L=L, bw=std(L)*length(L)^(-1/5), μz=mean(z), σz=std(z))
    end
    const ADIPOSE = adipose_studies()          # 43 studies · L=40 distinct lipid values · bw=4.69 · μz=-1.85 σz=0.98
    # Smoothed bootstrap on lipid × logit-normal on the protein share of the non-lipid remainder,
    # pushed through mass→volume. The lipid draw is rejected and redrawn until it lands in [50,99].
    function draw_wlp(seed, n; A=ADIPOSE)
        rng=MersenneTwister(seed); nL=length(A.L)
        [(l=A.L[rand(rng,1:nL)]+A.bw*randn(rng); while !(50≤l≤99); l=A.L[rand(rng,1:nL)]+A.bw*randn(rng); end;
          p=(100-l)/(1+exp(-(A.μz+A.σz*randn(rng)))); mass_to_vol(100-l-p,l,p)) for _ in 1:n]
    end
    function diverse_comps(seed, n)
        rng=MersenneTwister(seed); out=NTuple{3,Float64}[]
        for _ in 1:n; fl=0.05+0.9*rand(rng);fp=0.3*rand(rng);fw=1-fl-fp; fw<0.02&&(fl-=0.02-fw;fw=0.02); push!(out,(fw,fl,fp)); end
        out
    end
    md"`adipose_studies` → `ADIPOSE` (43 Woodard studies completed by closure; the lipid KDE + logit-normal fit, defined once) · `draw_wlp` (physiological test compositions) · `diverse_comps` (calibration + spanning stress test)"
end

# ╔═╡ aaaa0029-0000-4000-8000-000000000029
# Woodard & White 1986 Fig. 1, reproduced from the inlined ADIPOSE_CSV — the RAW rows, plotted so the
# table is visible without an external file. `draw_wlp` does not fit these rows: it fits the STUDIES
# `adipose_studies` completes out of them (fig_kde_generator_check, next cell).
# Colour = component, marker = provenance (● tabulated value, ✚ digitized from the figure).
let f=CM.Figure(size=(900,480))
    raw=readdlm(IOBuffer(ADIPOSE_CSV),','; header=false); hdr=string.(raw[1,:]); rows=raw[2:end,:]
    ci(x)=findfirst(==(x),hdr); cc,cl,cp,cv=ci("component"),ci("lipid_pct"),ci("component_pct"),ci("provenance")
    CWv=CM.RGBf(0.231,0.459,0.690); CPv=CM.RGBf(0.757,0.267,0.235); CAv=CM.RGBf(0.50,0.50,0.50)
    ax=CM.Axis(f[1,1];xlabel="lipid (mass %)",ylabel="component (mass %)",limits=(40,92,-2,56))
    CM.vlines!(ax,50;color=:gray,linestyle=:dash)
    CM.text!(ax,50.8,55;text="→ draw_wlp (physiological test comps) keeps lipid ≥ 50 %",color=:gray,fontsize=10,align=(:left,:top))
    for (comp,col) in (("water",CWv),("protein",CPv),("ash",CAv)), (prov,mk) in (("paper",:circle),("figure",:cross))
        s=[i for i in axes(rows,1) if string(rows[i,cc])==comp && string(rows[i,cv])==prov]
        isempty(s) && continue
        CM.scatter!(ax,[Float64(rows[i,cl]) for i in s],[Float64(rows[i,cp]) for i in s];color=col,marker=mk,markersize=10,label="$comp ($prov)")
    end
    CM.axislegend(ax;position=:rt,framevisible=false,labelsize=9)
    CM.Label(f[0,:],"Adipose composition vs lipid fraction — Woodard & White 1986 Fig. 1 · $(size(rows,1)) points, 7 studies · ● tabulated  ✚ digitized";fontsize=12,font=:bold)
    safe_save(joinpath(ASSET,"fig1_adipose_composition.png"),f); f
end

# ╔═╡ aaaa0035-0000-4000-8000-000000000035
# Does `draw_wlp` reproduce the adipose data it is fitted to? The generator is a smoothed bootstrap
# (lipid) × logit-normal (protein share of the remainder) pushed through mass→volume, so it has no
# closed form in (f_w,f_l,f_p): the check has to be a pushforward, not a formula.
# LEFT: the drawn cloud with the 43 completed studies on top. RIGHT: each marginal against the EXACT
# generative density, obtained by quadrature over the generator's two latents (l, z) on a 900×900
# grid — the analytic KDE and logit-normal weights carried through the deterministic map and binned.
# That is the true pushforward, not a curve fitted to the sample, so a histogram that departs from it
# is a sampling bug rather than a smoothing artifact. The lipid latent is REJECT-resampled into
# [50,99], so its density is the KDE truncated and RENORMALISED — no atoms on the endpoints, which is
# exactly what changed when the clamp came out (clamping left 1.6 % of the mass sitting on 50 and 99).
# Parameters come from ADIPOSE, never recomputed here: the figure cannot drift from the sampler.
let f=CM.Figure(size=(1420,848)), A=ADIPOSE, NDRAW=4000
    gen=draw_wlp(20260708,NDRAW)                     # same seed as §6's envelope draw ⇒ an exact prefix of that stream
    G=ntuple(c->[x[c] for x in gen],3); R=ntuple(c->[s.vol[c] for s in A.studies],3)
    EDG=(collect(range(0,0.50;length=46)),collect(range(0.45,1.0;length=46)),collect(range(0,0.30;length=46)))
    ls=range(50,99;length=900); zs=range(A.μz-5A.σz,A.μz+5A.σz;length=900)
    wl=[mean(exp.(-0.5.*((l.-A.L)./A.bw).^2)) for l in ls]; wl./=sum(wl)   # KDE truncated to [50,99], renormalised = the rejection sampler's law
    wz=[exp(-0.5*((z-A.μz)/A.σz)^2) for z in zs]; wz./=sum(wz)
    dens=[zeros(length(e)-1) for e in EDG]
    for (i,l) in enumerate(ls), (j,z) in enumerate(zs)
        wg=wl[i]*wz[j]; wg<1e-14 && continue
        p=(100-l)/(1+exp(-z)); v=mass_to_vol(100-l-p,l,p)
        for (k,e) in enumerate(EDG)
            b=searchsortedlast(e,v[k]); (1≤b≤length(e)-1) && (dens[k][b]+=wg/(e[b+1]-e[b])); end
    end
    gl=f[1,1]=CM.GridLayout(); gr=f[1,2]=CM.GridLayout(); CM.colsize!(f.layout,1,CM.Relative(0.5))
    ax3=CM.Axis3(gl[1,1];xlabel="f_w (water)",ylabel="f_l (lipid)",zlabel="f_p (protein)",
        azimuth=1.13π,elevation=0.14π,xreversed=true,titlesize=12,
        title="$(NDRAW) draws (colour = f_l)   ◆ = $(length(A.studies)) completed Woodard studies")
    CM.scatter!(ax3,G[1],G[2],G[3];color=G[2],colormap=:turbo,markersize=5.5,alpha=0.8)
    CM.scatter!(ax3,R[1],R[2],R[3];color=:black,marker=:diamond,markersize=16,strokecolor=:white,strokewidth=1.0)
    CM.Colorbar(gl[2,1];colormap=:turbo,limits=extrema(G[2]),label="f_l  (lipid volume fraction)",
        vertical=false,height=11,flipaxis=false)
    CM.rowsize!(gl,2,CM.Fixed(46))
    for (k,nm) in enumerate(("f_w  water","f_l  lipid","f_p  protein"))
        e=EDG[k]; ctr=(e[1:end-1].+e[2:end])./2
        ax=CM.Axis(gr[k,1];xlabel=nm,ylabel="density",title="marginal $nm",titlesize=11,limits=((e[1],e[end]),nothing))
        CM.hist!(ax,G[k];bins=e,normalization=:pdf,color=(:steelblue,0.6),strokewidth=0.4,strokecolor=:white)
        CM.lines!(ax,ctr,dens[k];color=CM.RGBf(0.45,0.10,0.62),linewidth=2.8,label="generative density (analytic pushforward)")
        CM.scatter!(ax,R[k],fill(-0.030maximum(dens[k]),length(R[k]));marker=:vline,markersize=11,color=(:black,0.75),
            label="completed studies (n=$(length(R[k])))")
        CM.vlines!(ax,mean(R[k]);color=:black,linewidth=2.5,label="real-data mean")
        CM.vlines!(ax,mean(G[k]);color=:red,linestyle=:dash,linewidth=2.5,label="sample mean")
        k==1 && CM.axislegend(ax;position=:rt,framevisible=false,labelsize=9)
    end
    CM.Label(f[0,:],"draw_wlp generator check — smoothed bootstrap over Woodard & White 1986 adipose (lipid ≥ 50 %), pushed to volume fractions\n$(length(A.studies)) studies completed by closure ($(count(s->s.direct,A.studies)) report protein directly, $(count(s->!s.direct,A.studies)) by closure) · lipid KDE on $(length(A.L)) distinct values, Scott bandwidth $(round(A.bw,digits=2)) mass % · logit-normal μ=$(round(A.μz,digits=2)) σ=$(round(A.σz,digits=2))";fontsize=12,font=:bold)
    safe_save(joinpath(ASSET,"fig_kde_generator_check.png"),f); f
end

# ╔═╡ aaaa0009-0000-4000-8000-000000000009
md"""## 4 · Stadium QRM-thorax phantom & forward acquisition
Faithful PCATSim geometry: fat-ring/muscle/lung **stadiums**, two lungs split by the mediastinal muscle
bridges, ribs, spine with vertebral arch, and a **heart cavity** holding the inserts. Heart holds **13
hex-packed ø19.9 mm circular inserts** (insert size *derived* from the recon pixel so an eroded core ≥ 225 mm²),
or **8×2 solid sectors** (held-out shape), or a single centred insert (integrated-HU size series).
Dual-kVp EICT (`:dd_fast`) → Cong water/iodine basis → FBP → VMI at 70 & 150 keV (`WLP_PAIR`)."""

# ╔═╡ aaaa0010-0000-4000-8000-000000000010
begin
    const ROD0 = 8; const VOXMM = 0.4                              # first insert label · phantom voxel (mm)
    const RECON_FOV_MM = 380.0; const RECON_N = 512               # recon geometry — SSoT (fov_cm × 10)
    const RECON_PX_MM  = RECON_FOV_MM / RECON_N                    # 0.7422 mm/recon-px (ROIs live on the recon grid)
    const HC_X, HC_Y = 185.0, 115.0                                # heart cavity centre (image-frame mm)
    const HEART_R_MM = 55.0
    const PACK_R_MM = 50.0; const EROSION_PX = 2; const MIN_AREA_MM2 = 225.0; const INSERT_GAP_MM = 2.5
    insert_radius_for_area(min_area, erosion_px, px=RECON_PX_MM) = sqrt(min_area/π) + erosion_px*px
    function pack_inserts(container_r, insert_r, gap)             # hex-lattice fill; count DERIVED from pixel size
        step=2insert_r+gap; h=step*sqrt(3)/2; Rc=container_r-insert_r; cs=NTuple{2,Float64}[]; nrow=ceil(Int,Rc/h)+1
        for row in -nrow:nrow; y=row*h; xoff=isodd(row) ? step/2 : 0.0
            for col in -(ceil(Int,Rc/step)+2):(ceil(Int,Rc/step)+2); x=col*step+xoff; hypot(x,y)≤Rc+1e-9 && push!(cs,(x,y)); end; end
        cs
    end
    const INS_R  = insert_radius_for_area(MIN_AREA_MM2, EROSION_PX)   # ø19.9 mm
    const HEARTC = pack_inserts(PACK_R_MM, INS_R, INSERT_GAP_MM)      # 13 packed insert centres (mm, rel heart)
    const NHEART = length(HEARTC)
    const SPARSE_RADII = [4.0,6.0,9.0,12.0]                           # integrated-HU size series (centred, one per sim)
    const SECT_R_MM = 50.0; const SECT_NANG = 8; const SECT_NRAD = 2; const NSECT = SECT_NANG*SECT_NRAD

    # shape primitives (ported from PCATSim generate_qrm_thorax.jl; mm; mutate mask)
    stad!(m,xs,ys,l,cx,cy,hs,r)=(r2=r*r;@inbounds for j in eachindex(ys);dy=ys[j]-cy;for i in eachindex(xs);dx=abs(xs[i]-cx)-hs;dxc=dx>0 ? dx : 0.0;dxc*dxc+dy*dy≤r2&&(m[i,j]=l);end;end)
    circ!(m,xs,ys,l,cx,cy,r)=(r2=r*r;@inbounds for j in eachindex(ys);dy=ys[j]-cy;for i in eachindex(xs);dx=xs[i]-cx;dx*dx+dy*dy≤r2&&(m[i,j]=l);end;end)
    rectxy!(m,xs,ys,l,xa,xb,ya,yb)=(@inbounds for j in eachindex(ys);y=ys[j];(y<ya||y>yb)&&continue;for i in eachindex(xs);xa≤xs[i]≤xb&&(m[i,j]=l);end;end)
    function ellr!(m,xs,ys,l,cx,cy,a,b,θ);ct=cos(θ);st=sin(θ);a2=a*a;b2=b*b;@inbounds for j in eachindex(ys);dy=ys[j]-cy;for i in eachindex(xs);dx=xs[i]-cx;xr=dx*ct+dy*st;yr=-dx*st+dy*ct;(xr*xr)/a2+(yr*yr)/b2≤1&&(m[i,j]=l);end;end;end
    function fbl!(m,xs,ys,l,cx,ly,hcy,hr,ra,yt,yb);acy=ly+ra;dy=acy-hcy;L=sqrt((hr+ra)^2-dy^2);ar2=ra^2;@inbounds for j in eachindex(ys);y=ys[j];(y<yt||y>yb)&&continue;dyc=y-acy;d2=dyc*dyc;for i in eachindex(xs);x=xs[i];abs(x-cx)>L&&continue;dxr=x-(cx+L);dxl=x-(cx-L);(dxr*dxr+d2≥ar2&&dxl*dxl+d2≥ar2)&&(m[i,j]=l);end;end;end
    function fbc!(m,xs,ys,l,cx,cyt,rt,cyb,rb,ra,yt,yb);Δr=rt-rb;Σ=rt+rb+2ra;Δy=cyb-cyt;cya=(cyt+cyb)/2+Δr*Σ/(2Δy);dy=cya-cyt;L=sqrt((rt+ra)^2-dy^2);ar2=ra^2;@inbounds for j in eachindex(ys);y=ys[j];(y<yt||y>yb)&&continue;dyc=y-cya;d2=dyc*dyc;for i in eachindex(xs);x=xs[i];abs(x-cx)>L&&continue;dxr=x-(cx+L);dxl=x-(cx-L);(dxr*dxr+d2≥ar2&&dxl*dxl+d2≥ar2)&&(m[i,j]=l);end;end;end
    function tcol!(m,xs,ys,l,cx,hwt,hwb,yt,yb);ih=1.0/(yb-yt);@inbounds for j in eachindex(ys);y=ys[j];(y<yt||y>yb)&&continue;hw=hwt+(hwb-hwt)*(y-yt)*ih;for i in eachindex(xs);abs(xs[i]-cx)≤hw&&(m[i,j]=l);end;end;end
    scl!(m,xs,ys,l,cx,cy,r)=(r2=r*r;@inbounds for j in eachindex(ys);y=ys[j];y<cy&&continue;dy=y-cy;for i in eachindex(xs);dx=xs[i]-cx;dx*dx+dy*dy≤r2&&(m[i,j]=l);end;end)
    function varch!(m,xs,ys,l;apex_y,base_y,base_hw,sagitta=1.0,only_over=0xFF);sl=base_hw/(base_y-apex_y);cc=sagitta>0;ar=cc ? (base_hw^2+sagitta^2)/(2sagitta) : 0.0;acy=cc ? base_y+ar-sagitta : 0.0;ar2=ar*ar;@inbounds for j in eachindex(ys);y=ys[j];(y<apex_y||y>base_y)&&continue;hw=(y-apex_y)*sl;for i in eachindex(xs);x=xs[i];abs(x-185.0)>hw&&continue;if cc;dx=x-185.0;dy=y-acy;dx*dx+dy*dy<ar2&&continue;end;(only_over==0xFF||m[i,j]==only_over)&&(m[i,j]=l);end;end;end

    function _phantom(lbl,mats; nz=40)
        m3=repeat(reshape(lbl,size(lbl)...,1),1,1,nz); vc=VOXMM/10
        pc=BS.create_phantom_from_mask(Array{Int,3}(m3),mats,(vc,vc,vc))
        (cpu=pc,gpu=BS.Phantom(to_gpu(pc.mask),pc.materials,pc.voxel_size,pc.origin,pc.extent))
    end
    function build_thorax(comps; centres=HEARTC, ins_r=INS_R, radii=nothing, sectors=nothing, contrast=nothing, nz=40)
        vs=VOXMM; W=round(Int,370/vs); H=round(Int,270/vs)
        xs=[(i-0.5)*vs for i in 1:W]; ys=[(j-0.5)*vs for j in 1:H]; lbl=zeros(UInt8,W,H)
        stad!(lbl,xs,ys,0x05,185.0,135.0,50.0,125.0); stad!(lbl,xs,ys,0x02,185.0,135.0,50.0,100.0); stad!(lbl,xs,ys,0x01,185.0,135.0,50.0,80.0)
        fbl!(lbl,xs,ys,0x02,185.0,55.0,115.0,55.0,5.0,55.0,70.0); fbc!(lbl,xs,ys,0x02,185.0,115.0,55.0,190.0,20.0,5.0,167.55,175.86)
        circ!(lbl,xs,ys,0x02,HC_X,HC_Y,HEART_R_MM)
        if sectors===nothing
            @assert length(comps)==length(centres)
            for (k,(cx,cy)) in enumerate(centres); circ!(lbl,xs,ys,UInt8(ROD0-1+k),HC_X+cx,HC_Y+cy,radii===nothing ? ins_r : radii[k]); end
        else
            nang,nrad=sectors; @assert length(comps)==nang*nrad
            @inbounds for j in 1:H, i in 1:W
                x=xs[i]-HC_X; y=ys[j]-HC_Y; d2=x*x+y*y; d2≤SECT_R_MM^2 || continue
                ri=min(nrad-1,floor(Int,sqrt(d2)/(SECT_R_MM/nrad))); ai=min(nang-1,floor(Int,mod(atan(y,x),2π)/(2π/nang)))
                lbl[i,j]=UInt8(ROD0+ri*nang+ai)
            end
        end
        ribs=((185.0,45.0,0.0),(71.4,71.4,-π/4),(45.0,135.0,π/2),(71.4,198.6,π/4),(298.6,71.4,π/4),(325.0,135.0,π/2),(298.6,198.6,-π/4))
        for (a,b,θ) in ribs; ellr!(lbl,xs,ys,0x03,a,b,8.0,2.5,θ); end
        for (a,b,θ) in ribs; ellr!(lbl,xs,ys,0x04,a,b,7.0,1.5,θ); end
        circ!(lbl,xs,ys,0x03,185.0,190.0,20.0)
        varch!(lbl,xs,ys,0x02;apex_y=201.05,base_y=216.0,base_hw=42.0,sagitta=1.0,only_over=0x01)
        varch!(lbl,xs,ys,0x03;apex_y=201.05,base_y=212.67,base_hw=32.66,sagitta=1.0)
        circ!(lbl,xs,ys,0x03,172.39,205.54,1.5); circ!(lbl,xs,ys,0x03,197.61,205.54,1.5)
        tcol!(lbl,xs,ys,0x03,185.0,9.0,2.5,211.67,214.67); rectxy!(lbl,xs,ys,0x03,182.5,187.5,214.67,230.0)
        scl!(lbl,xs,ys,0x03,185.0,230.0,2.5); circ!(lbl,xs,ys,0x04,185.0,190.0,18.0)
        if contrast!==nothing; (cx,cy,cr)=contrast; circ!(lbl,xs,ys,0x07,cx,cy,cr); end
        mats=Dict{Int,BS.XA.Material}(0=>BS.XA.Materials.air,1=>BS.XA.Materials.lung,2=>BS.XA.Materials.muscle,
            3=>BS.XA.Materials.corticalbone,4=>BS.XA.Materials.marrow_red,5=>BS.XA.Materials.adipose)
        contrast!==nothing && (mats[7]=BS.XA.Materials.gammex_472_i5_0)
        for k in 1:length(comps); mats[ROD0-1+k]=wlp_material(comps[k]...;name="ins$k"); end
        merge(_phantom(lbl,mats;nz=nz), (centres_mm=centres, ins_r=ins_r))
    end
    # wide detector (1300 cols ≈ 415 mm scan FOV ⊃ 350 mm fat ring) · bowtie=:none (no peripheral fade)
    const SCANNER=BS.Scanner(source_to_isocenter=625.6,source_to_detector=1100.0,detector_rows=256,detector_cols=1300,
        detector_row_size=0.625,detector_col_size=0.6,focal_spot_width=1.0,focal_spot_length=1.0,
        target_angle=10.0,flat_filter_material=:aluminum,flat_filter_thickness=2.5,bowtie_filter=:none,
        detector_material=:lumex,detector_depth=3.0,fill_factor_row=0.9,fill_factor_col=0.9,electronic_noise=0,detection_gain=10.0)
    function run_acq(pg; views=984,collimation=2.5,matrix=(RECON_N,RECON_N,3),fov_cm=RECON_FOV_MM/10,z_cm=0.1875,seed=1234,zmed=1)
        plow=BS.CTProtocol(kVp=80,mA=407*0.65,views=views,rotation_time=0.5,collimation_mm=collimation,additional_filters=[("Al",4.5)])
        phigh=BS.CTProtocol(kVp=140,mA=405*0.35,views=views,rotation_time=0.5,collimation_mm=collimation,additional_filters=[("Al",4.5)])
        so=BS.SimOptions(fidelity=:eict,use_noise=true,use_fill_factor=false,use_optical_crosstalk=false,use_scatter=false,projector=:dd_fast,seed=seed)
        ro=BS.ReconOptions(matrix_size=matrix,fov_cm=fov_cm,z_cm=z_cm)
        _sim(p)=begin ws=BS.create_eict_workspace(SCANNER,p,so,ro,pg);BS.simulate!(ws,pg,p,so);r=(sino=Array(ws.sinogram),geom=ws.geom);ws=nothing;GC.gc(true);r end
        slo=_sim(plow);shi=_sim(phigh); iod=BS.XA.Elements.Iodine;wat=BS.XA.Materials.water
        eL,ŵL=BS.resolve_source_spectrum_full(so,plow;scanner=SCANNER,geom=slo.geom,phantom=pg)
        eH,ŵH=BS.resolve_source_spectrum_full(so,phigh;scanner=SCANNER,geom=shi.geom,phantom=pg)
        μρ(m,e)=Float32[Float32(BS.compute_mass_μ_at_energy(m,Float64(E))) for E in e]
        basis=(ŵ_L=ŵL,p_L=μρ(iod,eL),q_L=μρ(wat,eL),ŵ_H=ŵH,p_H=μρ(iod,eH),q_H=μρ(wat,eH))
        slo_g=to_gpu(Float32.(slo.sino));shi_g=to_gpu(Float32.(shi.sino)); sy=similar(slo_g);fill!(sy,0f0);sc=similar(slo_g);fill!(sc,0f0)
        cws=BS.create_cong_workspace(slo_g,basis);BS.apply_cong!(cws,sy,sc,slo_g,shi_g;water_basis=(a=0f0,c=1f0))
        siod=Array(sy);swat=Array(sc);slo_g=shi_g=sy=sc=cws=nothing;GC.gc(true)
        _fbp(s)=begin g=to_gpu(Float32.(s));ws=BS.create_fdk_recon_workspace(g,slo.geom,matrix;filter=BS.SoftFilter());r=Array(BS.reconstruct!(ws,g,slo.geom));ws=g=nothing;GC.gc(true);Float32.(r) end
        viod=_fbp(siod);vwat=_fbp(swat)
        zmed>0&&(viod=BS.apply_median_z(viod;adjacent_slices=zmed);vwat=BS.apply_median_z(vwat;adjacent_slices=zmed))
        ciod=viod.*1000f0
        (hu_lo=BS.synth_vmi_2basis(vwat,ciod;energy_keV=ELO),hu_hi=BS.synth_vmi_2basis(vwat,ciod;energy_keV=EHI),geom=slo.geom)
    end
    function roi_cores(pc,geom,matrix,labels; radius_px=12)
        m3=BS.resample_to_recon(pc,geom,matrix;method=:nearest); midz=size(m3,3)÷2+1; m2=m3[:,:,midz]
        nx,ny=size(m2); out=Dict{Int,Vector{CartesianIndex{2}}}()
        for lab in labels; idx=findall(==(UInt8(lab)),m2); isempty(idx)&&continue
            cx=mean(getindex.(idx,1));cy=mean(getindex.(idx,2))
            out[lab]=[CartesianIndex(i,j) for j in 1:ny,i in 1:nx if (i-cx)^2+(j-cy)^2≤radius_px^2]; end
        (cores=out,midz=midz,m2=m2)
    end
    function collect_rois(acq,pc,label_comp; radius_px=12)
        rc=roi_cores(pc,acq.geom,(RECON_N,RECON_N,3),collect(keys(label_comp)); radius_px=radius_px); out=NamedTuple[]
        for (lab,c) in label_comp
            (haskey(rc.cores,lab)&&!isempty(rc.cores[lab]))||continue; ci=rc.cores[lab]
            v_lo=[Float64(acq.hu_lo[i,rc.midz]) for i in ci]; v_hi=[Float64(acq.hu_hi[i,rc.midz]) for i in ci]
            push!(out,(lab=lab,fw=c[1],fl=c[2],fp=c[3],v_lo=v_lo,v_hi=v_hi,m_lo=mean(v_lo),m_hi=mean(v_hi),s_lo=std(v_lo),s_hi=std(v_hi)))
        end
        (rois=out,midz=rc.midz,m2=rc.m2)
    end
    md"`build_thorax` (packed / sector / centred) · `run_acq` (1300-col, bowtie-free, 984-view) · `roi_cores`/`collect_rois`"
end

# ╔═╡ aaaa0011-0000-4000-8000-000000000011
md"## 5 · Inverse: calibration surface · noise · edge-preserving TV"

# ╔═╡ aaaa0012-0000-4000-8000-000000000012
begin
    poly2(hl,hh)=[1.0,hl,hh,hl^2,hh^2,hl*hh]; surf(c,hl,hh)=dot(c,poly2(hl,hh))
    quad_sigma(c,H)=c[1]*H^2+c[2]*H+c[3]
    fit_sigma_quad(hu,sig)=(X=hcat(hu.^2,hu,ones(length(hu)));c=X\sig;c[1]<0&&(Xa=hcat(hu,ones(length(hu)));ca=Xa\sig;c=[0.0,ca[1],ca[2]]);c)
    # For an unbiased, unit-slope estimator CCC = 2σ_t²/(2σ_t² + rmse²): it is a function of the
    # TRUE-value spread as much as of the error, so a wide test set INFLATES it and a narrow one
    # deflates it. sd_t therefore travels WITH the ccc it produced — quoting one without the other
    # is meaningless, and `ccc_at` lets a spread effect be told apart from an accuracy effect.
    function metrics(t,r)
        mt,mr=mean(t),mean(r);st2=mean((t.-mt).^2);sr2=mean((r.-mr).^2);str=mean((t.-mt).*(r.-mr))
        (ccc=2str/(st2+sr2+(mt-mr)^2),slope=str/st2,int=mr-str/st2*mt,rmse=sqrt(mean((r.-t).^2)),r2=1-sum((r.-t).^2)/sum((t.-mt).^2),sd_t=sqrt(st2))
    end
    ccc_at(sd, rmse) = 2sd^2/(2sd^2 + rmse^2)
    # coupled edge-preserving Huber-TV on (f_l,f_p); w = optional σ_f data weight (1/σ_f²). Never Gaussian.
    # λ is ABSOLUTE, weighed against w=1/σ_f² in `den` — so it must be O(w), not O(1). See aaaa0031
    # for the measurement that sets it; noisier data ⇒ smaller w ⇒ TV self-strengthens (that is the point).
    # NOTE λ has no default and no const: it is FITTED from calibration data (§6), so it cannot be
    # known here. Passing it explicitly is the point — a default would be a second, stale home for a
    # number the data owns. TV_ITERS/TV_EPS/TV_SIMPLEX are genuine choices, so they are consts.
    # λ may be a scalar OR a per-voxel matrix (the λ(f̂) model, §6): each voxel weighs its 4
    # neighbours with its OWN λ, so regularization strength follows the local composition.
    const TV_ITERS = 25; const TV_EPS = 0.04
    const TV_SIMPLEX = :once     # project the RESULT, never per sweep — per-sweep rectification is a
                                 # Jensen bias on any region mean drawn from the map (measured: §6.5)
    # `simplex` = when to project onto {f≥0, f_l+f_p≤1}. :each rectifies every sweep — which is the
    # per-voxel rectification this notebook refuses in the scoring path ("would bias the ROI mean
    # (Jensen)"), applied `iters` times. :once projects only the result; :never leaves it raw.
    function tv_coupled(yl,yp,mask; lambda,iters=TV_ITERS,eps=TV_EPS,w=nothing,simplex=TV_SIMPLEX)
        nx,ny=size(yl)
        fl=[mask[i,j] ? Float64(yl[i,j]) : 0.0 for i in 1:nx,j in 1:ny]; fp=[mask[i,j] ? Float64(yp[i,j]) : 0.0 for i in 1:nx,j in 1:ny]
        fl2=copy(fl);fp2=copy(fp); inb(i,j)=1≤i≤nx&&1≤j≤ny&&mask[i,j]
        smp(a,b)=(a=max(a,0.0);b=max(b,0.0);s=a+b;s>1 ? (a/s,b/s) : (a,b))
        for _ in 1:iters
            @inbounds for j in 1:ny,i in 1:nx
                mask[i,j] || (fl2[i,j]=fl[i,j];fp2[i,j]=fp[i,j];continue)
                wij = (w===nothing || !isfinite(w[i,j])) ? 1.0 : w[i,j]
                lam = lambda isa AbstractArray ? Float64(lambda[i,j]) : Float64(lambda)
                rl=wij*Float64(yl[i,j]);rp=wij*Float64(yp[i,j]);den=wij
                for (di,dj) in ((1,0),(-1,0),(0,1),(0,-1)); inb(i+di,j+dj)||continue
                    dl=fl[i+di,j+dj]-fl[i,j];dp=fp[i+di,j+dj]-fp[i,j];c=lam/max(sqrt(dl^2+dp^2),eps)
                    rl+=c*fl[i+di,j+dj];rp+=c*fp[i+di,j+dj];den+=c; end
                fl2[i,j],fp2[i,j] = simplex===:each ? smp(rl/den,rp/den) : (rl/den,rp/den)
            end
            fl,fl2=fl2,fl;fp,fp2=fp2,fp
        end
        simplex===:once && (@inbounds for j in 1:ny,i in 1:nx
            mask[i,j] && ((fl[i,j],fp[i,j])=smp(fl[i,j],fp[i,j])); end)
        ([mask[i,j] ? fl[i,j] : NaN for i in 1:nx,j in 1:ny],[mask[i,j] ? fp[i,j] : NaN for i in 1:nx,j in 1:ny])
    end
    # f_w is CLOSURE, never a fourth fitted channel — and never one-sided-clamped: max(1-a-b,0) ahead
    # of an ROI mean is the Jensen bias §5.3 refuses. One definition for all three consumers (deliver,
    # score_rois, wlp_apply); they used to carry three copies and drifted, which the `wlp_apply must
    # reproduce the delivered map` invariant caught. After a :once simplex projection the renormalised
    # a/s + b/s can exceed 1 by one ulp, so this legitimately returns ~-2.2e-16 on those voxels; that
    # is float round-off, not a negative fraction, and clamping it is not worth a second projection.
    fw_closure(fl,fp) = map((a,b)-> isnan(a) ? NaN : 1-a-b, fl, fp)
    dpoly_lo(hl,hh)=[0.0,1.0,0.0,2hl,0.0,hh]; dpoly_hi(hl,hh)=[0.0,0.0,1.0,0.0,2hh,hl]
    label_centroid(m2,lab)=(idx=findall(==(UInt8(lab)),m2); (mean(getindex.(idx,1)),mean(getindex.(idx,2))))
    md"`surf` (calibration) · `fit_sigma_quad` · `metrics` (RMSE, CCC + the true-value spread that produced it) · `ccc_at` · `tv_coupled` (σ\_f Huber-TV) · `fw_closure` (f\_w = 1−f\_l−f\_p, the single definition)"
end

# ╔═╡ aaaa0013-0000-4000-8000-000000000013
md"""## 6 · Run sims + calibrate + decode (cached)
4 calibration + 1 circular map + 1 sector map thorax; **two held-out test sets on identical geometry** — 5
circular + 4 sector each (n = 65 + 64 = 129 ROIs *per set*), one **physiological** (`draw_wlp`) and one
**spanning** (`diverse_comps`); 4 centred integrated-HU sims. First run ≈ 28 min on GPU; results cache to
`data/wlp_*_cache_70_150.jls`. Delete those to re-sim."""

# ╔═╡ aaaa0014-0000-4000-8000-000000000014
begin
    const PTAG   = "$(Int(ELO))_$(Int(EHI))"                       # pair-derived cache tag (each keV pair its own cache)
    const CACHE  = joinpath(DATA, "wlp_sim_cache_$(PTAG).jls")     # calibration + delivered-map thorax
    const TCACHE = joinpath(DATA, "wlp_test_cache_$(PTAG).jls")    # circular held-out test (5 sims)
    const ICACHE = joinpath(DATA, "wlp_int_cache_$(PTAG).jls")
    const SCACHE = joinpath(DATA, "wlp_sect_cache_$(PTAG).jls")
    const PCACHE = joinpath(DATA, "wlp_phys_cache_$(PTAG).jls")    # PHYSIOLOGICAL-range held-out test (5 circular + 4 sector)
    const CORE_RPX = round(Int, INS_R/RECON_PX_MM - EROSION_PX)   # eroded interior core ≈ 225 mm²
    const IFL = 0.85
    # One thorax acquisition → n eroded insert cores. `gen` is the composition DISTRIBUTION: it is what
    # separates the spanning set (diverse_comps, uniform over the triangle) from the physiological set
    # (draw_wlp, Woodard adipose KDE). Geometry, ROI count and per-ROI voxel counts are IDENTICAL; the
    # two sets differ in the distribution PLUS an independent noise draw (disjoint sim seeds), so the
    # comparison isolates the distribution up to one scan's worth of noise, not to zero.
    _cores(seed, cseed; gen=diverse_comps, n=NHEART, sectors=nothing, rpx=CORE_RPX) = begin
        comps = gen(cseed, n); ph = build_thorax(comps; sectors=sectors); acq = run_acq(ph.gpu; seed=seed)
        lc = Dict(ROD0-1+k => comps[k] for k in 1:n); r = collect_rois(acq, ph.cpu, lc; radius_px=rpx).rois
        img = (; seed, hu_lo=Array(acq.hu_lo), hu_hi=Array(acq.hu_hi), comps)   # full z-stack CT for raw export (shared geometry ⇒ map_m2 / smap_m2 labels)
        ph=nothing; GC.gc(true); (rois=r, img=img)
    end
    # ── calibration (4 sims) + delivered-map thorax ──
    if !isfile(CACHE)
        println("── running calibration + map thorax ──"); Random.seed!(1)
        calrois = NamedTuple[]; calsims = NamedTuple[]
        for (si,seed) in enumerate((11,12,13,14)); c=_cores(seed, 1000+si); append!(calrois, c.rois); push!(calsims, c.img); end
        mcomps = diverse_comps(777, NHEART); mph = build_thorax(mcomps); macq = run_acq(mph.gpu; seed=999)
        mrc = roi_cores(mph.cpu, macq.geom, (RECON_N,RECON_N,3), collect(ROD0:(ROD0+NHEART-1)))
        map_lo_v = Array(macq.hu_lo); map_hi_v = Array(macq.hu_hi); map_m2 = mrc.m2; mph=nothing; GC.gc(true)   # full z-stack; 2D map derived below
        serialize(CACHE, (; calrois, map_lo_v, map_hi_v, map_m2, mcomps, calsims))
    end
    Dm = deserialize(CACHE); calrois=Dm.calrois; map_lo_v,map_hi_v,map_m2,mcomps = Dm.map_lo_v,Dm.map_hi_v,Dm.map_m2,Dm.mcomps; calsims=Dm.calsims
    mmid = size(map_hi_v,3)÷2+1; map_lo = map_lo_v[:,:,mmid]; map_hi = map_hi_v[:,:,mmid]   # notebook figures/decode use the 2D mid slice
    # ── circular held-out test (5 sims → 65 ROIs; own cache) ──
    if !isfile(TCACHE)
        println("── running circular test thorax (5 sims) ──")
        testrois = NamedTuple[]; testsims = NamedTuple[]
        for (si,seed) in enumerate((201,202,203,204,205)); c=_cores(seed, 91260708+si); append!(testrois, c.rois); push!(testsims, c.img); end
        serialize(TCACHE, (; testrois, testsims))
    end
    Dt = deserialize(TCACHE); testrois = Dt.testrois; testsims = Dt.testsims
    # ── integrated-HU size series (one centred fat insert per sim) ──
    if !isfile(ICACHE)
        println("── running integrated-HU size series ──")
        isims = NamedTuple[]
        for r in SPARSE_RADII
            ip = build_thorax([(1-IFL-0.05,IFL,0.05)]; centres=[(0.0,0.0)], radii=[r]); ia = run_acq(ip.gpu; seed=Int(round(500+r)))
            im = size(ia.hu_hi,3)÷2+1; m2 = roi_cores(ip.cpu, ia.geom, (RECON_N,RECON_N,3), [ROD0]).m2
            push!(isims, (r=r, hu_lo=Array(ia.hu_lo[:,:,im]), hu_hi=Array(ia.hu_hi[:,:,im]), m2=m2)); ip=nothing; GC.gc(true)
        end
        serialize(ICACHE, (; isims))
    end
    isims = deserialize(ICACHE).isims
    # ── sector validation thorax (held-out shape) ──
    if !isfile(SCACHE)
        println("── running sector validation thorax ──")
        sectrois = NamedTuple[]; sectsims = NamedTuple[]
        for (si,seed) in enumerate((401,402,405,406))                # 4 sims → 64 ROIs
            sc = diverse_comps(70260708+si, NSECT); sp = build_thorax(sc; sectors=(SECT_NANG,SECT_NRAD)); sa = run_acq(sp.gpu; seed=seed)
            lc = Dict(ROD0-1+k => sc[k] for k in 1:NSECT); append!(sectrois, collect_rois(sa, sp.cpu, lc; radius_px=7).rois)
            push!(sectsims, (; seed, hu_lo=Array(sa.hu_lo), hu_hi=Array(sa.hu_hi), comps=sc)); sp=nothing; GC.gc(true)   # full z-stack
        end
        scomps = diverse_comps(70260800, NSECT); smph = build_thorax(scomps; sectors=(SECT_NANG,SECT_NRAD)); smacq = run_acq(smph.gpu; seed=403)
        smrc = roi_cores(smph.cpu, smacq.geom, (RECON_N,RECON_N,3), collect(ROD0:(ROD0+NSECT-1)))
        smap_lo_v = Array(smacq.hu_lo); smap_hi_v = Array(smacq.hu_hi); smap_m2 = smrc.m2; smph=nothing; GC.gc(true)   # full z-stack; 2D map derived below
        serialize(SCACHE, (; sectrois, smap_lo_v, smap_hi_v, smap_m2, scomps, sectsims))
    end
    DS = deserialize(SCACHE); sectrois=DS.sectrois; smap_lo_v,smap_hi_v,smap_m2,scomps = DS.smap_lo_v,DS.smap_hi_v,DS.smap_m2,DS.scomps; sectsims=DS.sectsims
    smid = size(smap_hi_v,3)÷2+1; smap_lo = smap_lo_v[:,:,smid]; smap_hi = smap_hi_v[:,:,smid]   # notebook figures/decode use the 2D mid slice

    # ── physiological-range held-out test ────────────────────────────────────────────────────────
    # The SAME 5 circular + 4 sector geometry and the SAME 65 + 64 = 129 ROI count as the spanning
    # test above, with the composition distribution changed (draw_wlp instead of diverse_comps).
    # Two sets differing in one factor PLUS an independent noise draw — the sim seeds are disjoint
    # (301-305/601,602,605,606 here vs 201-205/401,402,405,406 there), so the noise realisations are
    # not shared and an accuracy difference is attributable to the distribution only up to one scan's
    # noise. It is simulated rather than subset out of the spanning set because almost none of the
    # spanning ROIs fall in the physiological range (n_span_phys, measured below).
    # Seeds are disjoint from every other stream in the notebook: comp seeds 81260709‑13 / 60260709‑12,
    # sim seeds 301‑305 / 601,602,605,606. (Sector sim seeds are NOT 501,502,505,506 — 504/506/509/512
    # are taken by the integrated-HU size series at `seed=Int(round(500+r))`.)
    if !isfile(PCACHE)
        println("── running physiological-range test thorax (5 circular + 4 sector) ──")
        pcircrois = NamedTuple[]; pcircsims = NamedTuple[]
        for (si,seed) in enumerate((301,302,303,304,305))
            c = _cores(seed, 81260708+si; gen=draw_wlp); append!(pcircrois, c.rois); push!(pcircsims, c.img)
        end
        psectrois = NamedTuple[]; psectsims = NamedTuple[]
        for (si,seed) in enumerate((601,602,605,606))
            c = _cores(seed, 60260708+si; gen=draw_wlp, n=NSECT, sectors=(SECT_NANG,SECT_NRAD), rpx=7)
            append!(psectrois, c.rois); push!(psectsims, c.img)
        end
        serialize(PCACHE, (; pcircrois, pcircsims, psectrois, psectsims))
    end
    Dp = deserialize(PCACHE); pcircrois=Dp.pcircrois; pcircsims=Dp.pcircsims; psectrois=Dp.psectrois; psectsims=Dp.psectsims
    physrois = vcat(pcircrois, psectrois)

    # ── calibration: quadratic surface (point accuracy) + AFFINE lipid (integrals) + noise ladder ──
    m_lo_cal=[r.m_lo for r in calrois]; m_hi_cal=[r.m_hi for r in calrois]
    fwc=[r.fw for r in calrois]; flc=[r.fl for r in calrois]; fpc=[r.fp for r in calrois]
    Xc=reduce(vcat,[poly2(m_lo_cal[i],m_hi_cal[i])' for i in eachindex(m_lo_cal)])
    cw=Xc\fwc; cl=Xc\flc; cp=Xc\fpc                                       # unconstrained LS — pinning to theoretical corners bent near-pure-fat 3× (2026-07-14)
    Xa=hcat(ones(length(m_lo_cal)),m_lo_cal,m_hi_cal); cl_aff=Xa\flc                 # affine f_l — linear ⇒ commutes with the PSF
    r2fit(c,y)=1-sum((surf.(Ref(c),m_lo_cal,m_hi_cal).-y).^2)/sum((y.-mean(y)).^2)
    sc_lo=fit_sigma_quad(m_lo_cal,[r.s_lo for r in calrois]); sc_hi=fit_sigma_quad(m_hi_cal,[r.s_hi for r in calrois])
    res_lo=vcat([r.v_lo.-r.m_lo for r in calrois]...); res_hi=vcat([r.v_hi.-r.m_hi for r in calrois]...); ρ=cor(res_lo,res_hi)
    decode(a,b)=(x=surf(cw,a,b);y=surf(cl,a,b);z=surf(cp,a,b);s=x+y+z;(x/s,y/s,z/s))
    aff_l(a,b)=cl_aff[1]+cl_aff[2]*a+cl_aff[3]*b

    # ── out-of-triangle handling: noise-ellipse (Mahalanobis) MLE projection onto the simplex ──
    # The raw surface decode divides by the sum, so a noisy HU can decode to an INFEASIBLE
    # (negative) composition. The maximum-likelihood feasible composition is the point on the
    # decomposition triangle closest to the measurement in the noise metric Σ⁻¹ (not Euclidean:
    # σ₇₀≫σ₁₅₀ and ρ≈0.79, so the noise ball is a tilted ellipse). G maps (f_l,f_p) → measured HU;
    # bias_hu = mean(recon − linear-mix theory) over the cal rods de-biases the exact inverse.
    Gmat = [PL[1]-PW[1] PP[1]-PW[1]; PL[2]-PW[2] PP[2]-PW[2]]
    Σhu  = (s70=std(res_lo); s150=std(res_hi); [s70^2 ρ*s70*s150; ρ*s70*s150 s150^2])
    Σinv = inv(Σhu); Amet = Gmat' * Σinv * Gmat                    # metric on (f_l,f_p)
    bias_hu = [mean(m_lo_cal .- [r.fl*PL[1]+r.fp*PP[1] for r in calrois]),
               mean(m_hi_cal .- [r.fl*PL[2]+r.fp*PP[2] for r in calrois])]
    insimplex(fl,fp) = fl≥-1e-9 && fp≥-1e-9 && (fl+fp)≤1+1e-9
    function proj_simplex(θ)                                        # θ=(f_l,f_p); Mahalanobis-closest vertex/edge
        insimplex(θ...) && return θ
        V=([0.0,0.0],[1.0,0.0],[0.0,1.0]); best=V[1]; bd=Inf        # water, lipid, protein corners
        for (p,q) in ((V[1],V[2]),(V[1],V[3]),(V[2],V[3]))
            u=q.-p; t=clamp(dot(u,Amet*(collect(θ).-p))/dot(u,Amet*u),0.0,1.0); c=p.+t.*u
            dv=c.-collect(θ); d=dot(dv,Amet*dv); d<bd && (bd=d; best=c)
        end
        (best[1],best[2])
    end
    # feasible decode: interior → validated surface; exterior → bias-corrected G-inverse, MLE-projected
    function decode_feas(a,b)
        r=(surf(cw,a,b),surf(cl,a,b),surf(cp,a,b))
        all(r.≥-1e-9) && (s=sum(r); return (r[1]/s,r[2]/s,r[3]/s))
        θ=Gmat\([a,b].-bias_hu); (fl,fp)=proj_simplex((θ[1],θ[2])); (1-fl-fp,fl,fp)
    end

    # ── cached-ROI diagnostics ONLY (out-of-triangle rate + pool-then-decode). The SCORED numbers are
    # NOT here: they come from the delivered estimator via score_rois below, once fullfield/
    # sigma_f_weight exist. One estimator feeds fig5, the §8 table and the model TOML together.
    allrois=vcat(testrois,sectrois)
    # How far apart the two distributions actually are — measured, not asserted: the fraction of the
    # SPANNING ROIs that land inside the physiological marginal 95% box. Small ⇒ the physiological set
    # cannot be recovered by subsetting the spanning one, which is why it is simulated. (This is the
    # draw that used to feed the dead Bayesian prior; same seed, a job it actually has.)
    _envelope = draw_wlp(20260708, 20000)
    _pbox = ntuple(c->(v=sort([x[c] for x in _envelope]); (v[round(Int,0.025*length(v))], v[round(Int,0.975*length(v))])), 3)
    n_span_phys = count(all(_pbox[c][1] ≤ r[c] ≤ _pbox[c][2] for c in 1:3) for r in ((x.fw,x.fl,x.fp) for x in allrois))
    tfw_c=[r.fw for r in allrois]; tfl_c=[r.fl for r in allrois]; tfp_c=[r.fp for r in allrois]
    pfl_pool=[decode(r.m_lo,r.m_hi)[2] for r in allrois]; ml_pool=metrics(tfl_c,pfl_pool)

    # ── out-of-triangle diagnostic + feasible pooled decode (noise-ellipse MLE) ──
    # Per-voxel decodes leave the simplex under noise; that is EXPECTED (a near-edge composition
    # scattered by ε). We do NOT project per-voxel — rectifying each voxel before averaging would
    # bias the ROI mean (Jensen). We report the per-voxel infeasible rate, then deliver the pooled
    # ROI decode through decode_feas so any ROI whose MEAN still lands outside is MLE-projected.
    # TV_SIMPLEX=:once obeys the same rule inside the map: :each rectified on all TV_ITERS sweeps and
    # cost 0.03 of f_l slope — the very Jensen bias this paragraph refuses. See the clamp test.
    nvox_all=sum(length(r.v_lo) for r in allrois)
    nvox_out=sum(count(any(decode(r.v_lo[j],r.v_hi[j]).<-1e-6) for j in eachindex(r.v_lo)) for r in allrois)
    nroi_out=count(any(decode(r.m_lo,r.m_hi).<-1e-6) for r in allrois)
    pfeas=[decode_feas(r.m_lo,r.m_hi) for r in allrois]                 # feasible-by-construction ROI composition
    pfw_feas=getindex.(pfeas,1); pfl_feas=getindex.(pfeas,2); pfp_feas=getindex.(pfeas,3)
    mw_feas=metrics(tfw_c,pfw_feas); ml_feas=metrics(tfl_c,pfl_feas); mp_feas=metrics(tfp_c,pfp_feas)

    # ── delivered map: per-voxel decode over gated soft tissue + σ_f-weighted edge-preserving Huber-TV ──
    const SOFT_HU_LO, SOFT_HU_HI = -300.0, 250.0
    # Per-voxel variance of (f_l,f_p): the measured σ(HU) ladder pushed through the decode gradient
    # (delta method), with the inter-energy correlation ρ. SURE needs the two components separately,
    # so they are the SSoT here and the TV weight is derived from them rather than recomputed.
    function sigma_f_var(h_lo,h_hi)
        vl=fill(NaN,size(h_hi)); vp=fill(NaN,size(h_hi))
        for I in CartesianIndices(h_hi); (SOFT_HU_LO<h_hi[I]<SOFT_HU_HI)||continue
            hl=Float64(h_lo[I]);hh=Float64(h_hi[I]); sig_lo=quad_sigma(sc_lo,hl);sig_hi=quad_sigma(sc_hi,hh)
            g_lo_l=dot(cl,dpoly_lo(hl,hh));g_hi_l=dot(cl,dpoly_hi(hl,hh)); g_lo_p=dot(cp,dpoly_lo(hl,hh));g_hi_p=dot(cp,dpoly_hi(hl,hh))
            vl[I]=g_lo_l^2*sig_lo^2+g_hi_l^2*sig_hi^2+2ρ*g_lo_l*g_hi_l*sig_lo*sig_hi
            vp[I]=g_lo_p^2*sig_lo^2+g_hi_p^2*sig_hi^2+2ρ*g_lo_p*g_hi_p*sig_lo*sig_hi
        end; (vl=vl, vp=vp)
    end
    sigma_f_weight(h_lo,h_hi)=(v=sigma_f_var(h_lo,h_hi); map((a,b)->1.0/max(a+b,1e-6), v.vl, v.vp))
    function fullfield(h_lo,h_hi)
        fw=fill(NaN,size(h_hi));fl=copy(fw);fp=copy(fw)
        for I in CartesianIndices(h_hi); (SOFT_HU_LO<h_hi[I]<SOFT_HU_HI)||continue
            d=decode(Float64(h_lo[I]),Float64(h_hi[I])); fw[I]=d[1];fl[I]=d[2];fp[I]=d[3]; end
        (fw,fl,fp)
    end
    # ── λ is FITTED, on CALIBRATION data only ────────────────────────────────────────────────────
    # The held-out scans (circular test + sector) must never inform λ, or "held-out" is a fiction and
    # every number in §8 is a training score. The 4 calibration thoraxes already carry GT comps and
    # full images, so the fit has everything it needs without touching them.
    #
    # Objective: per-voxel RMSE vs GT over the calibration cores — the exact quantity TV exists to
    # reduce. Minimised by golden-section on log₁₀λ: the curve is unimodal in log λ (noise-limited on
    # the left, bias-limited on the right), there is no gradient, and a bracket search needs no
    # dependency. λ therefore has no literal anywhere — move the scanner or the keV pair and it refits.
    core_idx(m2,lab,rpx)=(idx=findall(==(UInt8(lab)),m2); isempty(idx) ? CartesianIndex{2}[] :
        (cx=mean(getindex.(idx,1));cy=mean(getindex.(idx,2)); [I for I in idx if (I[1]-cx)^2+(I[2]-cy)^2≤rpx^2]))
    _midz(v)=size(v,3)÷2+1
    # Per-scan prep, computed ONCE: the decode, σ_f, the TV weight, the gate, and the core index
    # lists. core_idx is a findall over the whole 512² label map per insert — hoisting it out of the
    # λ loop removes ~13 full-image scans per scan per λ evaluation. Every scan here shares HEARTC
    # geometry, so the cores are identical; they are still stored per-scan to keep the loop uniform.
    CALCORES = [core_idx(map_m2, ROD0-1+k, CORE_RPX) for k in 1:NHEART]
    CALPREP  = Vector{Any}(undef, length(calsims))
    Threads.@threads for i in eachindex(calsims)                     # 4 scans, 4 threads, no shared state
        s = calsims[i]
        lo = s.hu_lo[:,:,_midz(s.hu_lo)]; hi = s.hu_hi[:,:,_midz(s.hu_hi)]
        v  = sigma_f_var(lo,hi); f0 = fullfield(lo,hi)
        CALPREP[i] = (img=s, m2=map_m2, rpx=CORE_RPX, nins=NHEART, cores=CALCORES,
                      P=(f0=f0, v=v, w=map((a,b)->1.0/max(a+b,1e-6), v.vl, v.vp), gate=.!isnan.(f0[2])))
    end
    # Threaded over scans and accumulated as per-scan partials — no shared vectors, so the result is
    # identical to the serial sum (and independent of thread count), just ~nthreads× faster.
    function cal_pv_rmse(lam; simplex=TV_SIMPLEX)                    # per-voxel RMSE vs GT, CALIBRATION only
        part = Vector{Tuple{Float64,Int}}(undef, length(CALPREP))
        Threads.@threads for i in eachindex(CALPREP)
            s = CALPREP[i]
            lamr = lam === :model ? lambda_map(s.P.f0) : lam         # λ(f̂) map, built per scan (defined below)
            fl,fp = (lamr isa Number && lamr≤0) ? (s.P.f0[2],s.P.f0[3]) :
                    tv_coupled(s.P.f0[2],s.P.f0[3],s.P.gate; lambda=lamr,w=s.P.w,simplex=simplex)
            F=(map((a,b)-> isnan(a) ? NaN : max(1-a-b, 0.0), fl,fp), fl, fp)
            se=0.0; n=0
            for k in 1:s.nins, I in s.cores[k], c in 1:3
                isfinite(F[c][I]) || continue
                se += (F[c][I]-s.img.comps[k][c])^2; n += 1
            end
            part[i]=(se,n)
        end
        sqrt(sum(first.(part))/sum(last.(part)))
    end
    function golden_min(f,lo,hi; tol=0.02)                           # 1-D min of a unimodal f on [lo,hi]
        φ=(sqrt(5)-1)/2; a,b=lo,hi
        c=b-φ*(b-a); d=a+φ*(b-a); fc=f(c); fd=f(d); n=2
        while (b-a)>tol
            if fc<fd; b,d,fd=d,c,fc; c=b-φ*(b-a); fc=f(c)
            else;     a,c,fc=c,d,fd; d=a+φ*(b-a); fd=f(d); end
            n+=1
        end
        x=(a+b)/2; (x=x, f=f(x), n=n+1)
    end
    _gold = golden_min(u->cal_pv_rmse(10.0^u), -1.0, 2.0; tol=0.02)  # λ∈[0.1,100]; tol ⇒ λ to ~5%
    LAM_GT = round(10.0^_gold.x, digits=2)                           # GT-supervised reference (phantom only)
    # unimodality is an assumption of golden-section, so check the bracket rather than trust it
    _uni_ok = cal_pv_rmse(LAM_GT) ≤ min(cal_pv_rmse(LAM_GT/3), cal_pv_rmse(LAM_GT*3)) + 1e-9

    # ── λ(f̂): the composition-adaptive λ ────────────────────────────────────────────────────────
    # One λ for every tissue is a compromise: the per-voxel optimum trades noise (σ_f, a function of
    # composition through the σ(HU) ladder) against bleed-in bias (insert↔muscle contrast, also a
    # function of composition). So the optimum is measured per (scan, insert) on CALIBRATION — one
    # TV per scan per grid λ, shared by all inserts — and log₁₀λ* is regressed on (f_l, f_p). At
    # deployment λ is evaluated per voxel at the raw decode clamped onto the simplex: observable on
    # any image, no GT needed. The COEFFICIENTS are still supervised by THIS chain's phantom GT — a
    # new scanner/dose refits them (the TOML carries the recipe); the FORM is what transfers.
    # Grid must bracket the optimum for BOTH geometries or λ* is censored, not measured: at the
    # original [0.3, 100] ceiling the sector wedges pinned at 100 (large, low-surface-to-volume
    # regions ⇒ smoothing is nearly free there), which silently turned their λ* into the ceiling
    # value and made any slope fitted through them meaningless. Extended until nothing pins.
    LAMS_FIT = 10.0 .^ range(-0.5, 3.5, length=17)
    LGL = log10.(LAMS_FIT); _lgh = LGL[2]-LGL[1]
    function cal_insert_rmse(lam)                    # per-(scan,insert) per-voxel RMSE at one λ
        out = fill(NaN, length(CALPREP), NHEART)
        Threads.@threads for i in eachindex(CALPREP)
            s = CALPREP[i]
            fl,fp = tv_coupled(s.P.f0[2],s.P.f0[3],s.P.gate; lambda=lam,w=s.P.w)
            F=(map((a,b)-> isnan(a) ? NaN : max(1-a-b, 0.0), fl,fp), fl, fp)
            for k in 1:s.nins
                se=0.0; n=0
                for I in s.cores[k], c in 1:3
                    isfinite(F[c][I]) || continue; se += (F[c][I]-s.img.comps[k][c])^2; n += 1
                end
                n>0 && (out[i,k]=sqrt(se/n))
            end
        end
        out
    end
    _lcurves = [cal_insert_rmse(l) for l in LAMS_FIT]
    function refine_min(ys)                          # grid argmin + parabolic vertex on log₁₀λ
        j = argmin(ys)
        (j==1 || j==length(ys)) && return LGL[j]     # pinned at the grid edge — reported below
        y1,y2,y3 = ys[j-1],ys[j],ys[j+1]; d = y1-2y2+y3
        d≤0 ? LGL[j] : clamp(LGL[j] + _lgh*(y1-y3)/(2d), LGL[j-1], LGL[j+1])
    end
    lam_fl=Float64[]; lam_fp=Float64[]; lam_y=Float64[]; _sfl_diag=Float64[]
    for i in eachindex(CALPREP), k in 1:NHEART
        ys = [_lcurves[j][i,k] for j in eachindex(LAMS_FIT)]
        all(isfinite,ys) || continue
        push!(lam_y, refine_min(ys))
        push!(lam_fl, CALPREP[i].img.comps[k][2]); push!(lam_fp, CALPREP[i].img.comps[k][3])
        # σ_f at this insert's own HU pair — the ONLY channel that is a pure per-voxel composition
        # quantity, hence geometry-free by construction. Kept so "is the λ↔material trend just the
        # noise model?" can be answered with a number instead of a story.
        s = CALPREP[i].img
        a = mean(Float64(s.hu_lo[:,:,_midz(s.hu_lo)][I]) for I in CALPREP[i].cores[k])
        b = mean(Float64(s.hu_hi[:,:,_midz(s.hu_hi)][I]) for I in CALPREP[i].cores[k])
        gl = (dot(cl,dpoly_lo(a,b)), dot(cl,dpoly_hi(a,b))); σa = quad_sigma(sc_lo,a); σb = quad_sigma(sc_hi,b)
        push!(_sfl_diag, sqrt(max(gl[1]^2*σa^2 + gl[2]^2*σb^2 + 2ρ*gl[1]*gl[2]*σa*σb, 1e-12)))
    end
    # A λ* pinned to a grid edge is CENSORED — the objective never turned back up inside the
    # bracket, so that insert has no measured optimum. Regressing through it fits the bracket,
    # not the data, so those points are DROPPED (and counted) rather than silently included.
    _sat = [y ≥ LGL[end]-1e-9 || y ≤ LGL[1]+1e-9 for y in lam_y]; _nsat = count(_sat)
    _keep = .!_sat
    Xlam = hcat(ones(count(_keep)), lam_fl[_keep], lam_fp[_keep]); _ylam = lam_y[_keep]
    LM_C = Xlam\_ylam                                                # log₁₀λ = c₀ + c₁f_l + c₂f_p
    r2_lam = 1 - sum((Xlam*LM_C .- _ylam).^2)/sum((_ylam .- mean(_ylam)).^2)
    # t-statistics: R² alone can't say whether the composition dependence is real or noise, and
    # that is the whole claim behind shipping a model instead of a number.
    _lam_s2 = sum((Xlam*LM_C .- _ylam).^2)/(length(_ylam)-size(Xlam,2)); _lam_cov = _lam_s2*inv(Xlam'Xlam)
    _lam_se = [sqrt(_lam_cov[i,i]) for i in 1:size(Xlam,2)]; _tstat = LM_C ./ _lam_se
    # Is the trend just the noise model? Regress λ* on log σ_f alone, then beside the fractions.
    _lsig = log10.(_sfl_diag[_keep])
    _Xs = hcat(ones(length(_ylam)), _lsig); _cs = _Xs\_ylam
    _r2_sig = 1 - sum((_Xs*_cs .- _ylam).^2)/sum((_ylam .- mean(_ylam)).^2)
    _Xj = hcat(Xlam, _lsig); _cj = _Xj\_ylam; _rj = _ylam .- _Xj*_cj
    _Cj = (sum(_rj.^2)/(length(_ylam)-size(_Xj,2)))*inv(_Xj'_Xj); _t_sig = _cj[4]/sqrt(_Cj[4,4])
    # λ evaluation clamps f̂ onto the simplex FIRST — this is not the scoring path (no Jensen
    # concern), it only keeps a noise-blown f̂ from exponentiating λ off the fitted range.
    lam_at(fl,fp) = (l=clamp(fl,0.0,1.0); p=clamp(fp,0.0,1.0-l);
                     10.0^clamp(LM_C[1]+LM_C[2]*l+LM_C[3]*p, LGL[1], LGL[end]))
    lambda_map(f0) = map((l,p)->(isnan(l)||isnan(p)) ? 0.0 : lam_at(l,p), f0[2], f0[3])

    # ── Is the noise white? SURE's central assumption, so measure it BEFORE relying on it. ───────
    # Residual = HU − per-core mean on the eroded calibration cores (no PV edges). §6.5 displays this.
    function resid_img(h,m2,nins,rpx)
        r=fill(NaN,size(h))
        for k in 1:nins; ci=core_idx(m2,ROD0-1+k,rpx); isempty(ci)&&continue
            mu=mean(Float64(h[I]) for I in ci); for I in ci; r[I]=Float64(h[I])-mu; end; end
        r
    end
    function acf1d(r,maxlag,dim)
        s2=mean(x^2 for x in r if isfinite(x)); out=Float64[]
        for d in 0:maxlag
            acc=0.0;n=0
            for J in CartesianIndices(r)
                K=dim==1 ? CartesianIndex(J[1]+d,J[2]) : CartesianIndex(J[1],J[2]+d)
                checkbounds(Bool,r,K)||continue; (isfinite(r[J])&&isfinite(r[K]))||continue
                acc+=r[J]*r[K];n+=1
            end
            push!(out,acc/max(n,1)/s2)
        end; out
    end
    _cal1 = calsims[1]                                   # a CALIBRATION scan, not the display/test thoraxes
    rimg_hi = resid_img(_cal1.hu_hi[:,:,_midz(_cal1.hu_hi)], map_m2, NHEART, CORE_RPX)
    const ACF_LAG = 6
    acf_x = acf1d(rimg_hi,ACF_LAG,1); acf_y = acf1d(rimg_hi,ACF_LAG,2)
    acf_len = 1+2*sum(max.(acf_x[2:end],0.0))            # ≈ voxels per independent sample along x

    # ── SURE: RESULT ONLY. The estimator is not re-run — it cost ~50 TV solves per execution to
    # re-derive a number that does not ship, and whose precision is illusory anyway (below).
    #
    # WHAT WAS MEASURED (2026-07-15, this scanner / 70-150 keV / :once, MC-SURE with a correlated
    # probe — the white-noise probe returns a NEGATIVE risk here, impossible for an MSE, because the
    # noise is not white: lag-1 ACF ≈ 0.45). A GT-free rule lands at λ ≈ 4–8 and UNDER-smooths
    # relative to the GT-supervised λ=12, costing ×1.02–1.23 in calibration per-voxel RMSE.
    #
    # The range is not sloppiness: the SURE basin is only ~9% deep, so a one-probe MC argmin is seed
    # noise. Re-seeding moved it 4.42 → 8.0 and the cost ×1.23 → ×1.02. Read it as an order of
    # magnitude, never as a number. Full derivation and both probes: git 8bba550 / 89d9153.
    #
    # STALE IF THE CONFIG MOVES. Unlike LAM_GT (refitted every run), this is a recorded measurement
    # for THIS keV pair and scanner. Change WLP_PAIR or the dose and it no longer describes anything
    # — re-derive it from the git history above rather than trusting the constant.
    const LAM_SURE = 8.0                                             # recorded, NOT fitted; does NOT ship
    const LAM_SURE_RANGE = (4.0, 8.0)                                # seed-to-seed spread of the argmin

    # ── What ships: the global GT λ. λ(f̂) is fitted, available, and NOT the default. ───────────
    # Rejecting λ(f̂) is not selection-on-held-out: it loses on the sector at the SAME quantity it
    # was optimised for (per-voxel RMSE), which is precisely what a held-out geometry is for. The
    # global λ's own held-out cost is at the ROI level — a different quantity from its objective —
    # so it is reported, not disqualifying. Pass lambda=:model anywhere to use the surface.
    TV_LAMBDA  = LAM_GT
    _rmse_gt    = cal_pv_rmse(LAM_GT)
    _rmse_model = cal_pv_rmse(:model)
    _model_cost = _rmse_model/_rmse_gt                               # <1 ⇒ λ(f̂) beats the global λ on cal
    _sure_cost = cal_pv_rmse(LAM_SURE)/_rmse_gt                      # cheap: 1 λ, reused by fig10 + §8
    const LAMBDA_MODEL_SHIPS = false          # ← the one switch; TOML mirrors it for the consumers
    function deliver(m_lo,m_hi,m2,comps; lambda=TV_LAMBDA, simplex=TV_SIMPLEX)
        f0=fullfield(m_lo,m_hi); gate=.!isnan.(f0[2]); w=sigma_f_weight(m_lo,m_hi)
        lam = lambda === :model ? lambda_map(f0) : lambda
        fl_tv,fp_tv=tv_coupled(f0[2],f0[3],gate; lambda=lam,w=w,simplex=simplex)
        fw_tv=fw_closure(fl_tv, fp_tv)
        rec=cat(fw_tv,fl_tv,fp_tv;dims=3); tru=fill(NaN,size(m2)...,3); recgt=fill(NaN,size(m2)...,3)
        for k in 1:length(comps); lab=ROD0-1+k
            idx=findall(==(UInt8(lab)),m2); isempty(idx)&&continue
            d=decode(mean(Float64(m_lo[I]) for I in idx),mean(Float64(m_hi[I]) for I in idx))
            for I in idx; tru[I,1],tru[I,2],tru[I,3]=comps[k]; recgt[I,1],recgt[I,2],recgt[I,3]=d; end
        end
        (rec=rec,tru=tru,recgt=recgt)
    end
    circ = deliver(map_lo,map_hi,map_m2,mcomps)
    sect = deliver(smap_lo,smap_hi,smap_m2,scomps)
    recmap=circ.rec; truemap=circ.tru; recmap_gt=circ.recgt
    # The same two maps under λ(f̂), so "does the adaptive λ actually help?" is answered on the
    # delivered product — and on the HELD-OUT sector shape, which is the question that matters.
    circ_mod = deliver(map_lo,map_hi,map_m2,mcomps; lambda=:model)
    sect_mod = deliver(smap_lo,smap_hi,smap_m2,scomps; lambda=:model)
    function pv_stats(rec,m2,comps,rpx)                      # per-voxel f_l vs GT on the eroded cores
        t=Float64[];r=Float64[];sds=Float64[]
        for k in 1:length(comps); ci=core_idx(m2,ROD0-1+k,rpx); isempty(ci)&&continue
            v=[rec[I,2] for I in ci if isfinite(rec[I,2])]; isempty(v)&&continue
            append!(t,fill(comps[k][2],length(v))); append!(r,v); push!(sds,std(v))
        end
        (rmse=sqrt(mean((r.-t).^2)), sd=mean(sds))
    end
    _pv = [(nm=nm, model=pv_stats(M.rec,m2,c,rpx).rmse, global_=pv_stats(G.rec,m2,c,rpx).rmse)
           for (G,M,m2,c,rpx,nm) in ((circ,circ_mod,map_m2,mcomps,CORE_RPX,"circular\n(calibration geometry)"),
                                     (sect,sect_mod,smap_m2,scomps,7,"sector\n(HELD-OUT shape)"))]
    _sect_ratio = _pv[2].model/_pv[2].global_            # >1 ⇒ the model does NOT transfer in shape

    # ── the scored estimator IS the delivered one ────────────────────────────────────────────────
    # One enumeration of the held-out cores, run through the same chain the map ships (per-voxel
    # decode → σ_f Huber-TV → simplex). fig5, the §8 table and wlp_model_*.toml all read mw/ml/mp,
    # so TV_LAMBDA/TV_SIMPLEX move plot, table and snapshot together — nothing is transcribed.
    # Every scan reuses its geometry's label map (only comps differ per scan), so the cores are
    # recoverable from the stored images; the asserts below pin this to the cached n.
    # These are REPORTED, never optimised against — λ was already fixed above, on calibration.
    # Same hoisting as CALPREP: the decode, σ_f weight, gate and core lists do not depend on λ, so
    # they are computed once per scan. score_rois is called once per λ by the §6.5 sweep — leaving
    # fullfield in the λ loop meant re-decoding 9 × 512² on every evaluation.
    SECT_CORES = [core_idx(smap_m2, ROD0-1+k, 7) for k in 1:NSECT]
    # Both held-out sets share these two geometries exactly (only comps differ per scan), so the label
    # maps and core index lists belong to the GEOMETRY, not the scan — hoisted once and reused by the
    # spanning prep and the physiological prep alike. Same hoisting rationale as CALPREP above.
    _sims(cs, ss) = vcat([(img=s,m2=map_m2, rpx=CORE_RPX,nins=NHEART,geom=:circular,cores=CALCORES)   for s in cs],
                         [(img=s,m2=smap_m2,rpx=7,       nins=NSECT, geom=:sector,  cores=SECT_CORES) for s in ss])
    function _prep(sims)
        P = Vector{Any}(undef, length(sims))
        Threads.@threads for i in eachindex(sims)
            s = sims[i]
            lo=s.img.hu_lo[:,:,_midz(s.img.hu_lo)]; hi=s.img.hu_hi[:,:,_midz(s.img.hu_hi)]
            f0=fullfield(lo,hi)
            P[i] = (; s..., P=(f0=f0, gate=.!isnan.(f0[2]), w=sigma_f_weight(lo,hi)))
        end
        P
    end
    TESTSIMS = _sims(testsims,  sectsims);  TESTPREP = _prep(TESTSIMS)   # spanning (diverse_comps)
    PHYSSIMS = _sims(pcircsims, psectsims); PHYSPREP = _prep(PHYSSIMS)   # physiological (draw_wlp)
    function score_rois(prep=TESTPREP; lambda=TV_LAMBDA, simplex=TV_SIMPLEX)
        parts = Vector{Vector{NamedTuple}}(undef, length(prep))
        Threads.@threads for i in eachindex(prep)
            s = prep[i]; o = NamedTuple[]
            lamr = lambda === :model ? lambda_map(s.P.f0) : lambda
            fl,fp = (lamr isa Number && lamr≤0) ? (s.P.f0[2],s.P.f0[3]) :
                    tv_coupled(s.P.f0[2],s.P.f0[3],s.P.gate; lambda=lamr,w=s.P.w,simplex=simplex)
            # f_w by closure, never max(.,0): a one-sided projection ahead of the ROI mean below is
            # exactly the Jensen bias §5.3 refuses. Inert to one ulp on the delivered path
            # (simplex=:once) but live at λ≤0, where it moved the raw f_w slope 1.009→0.903.
            D=(fw_closure(fl,fp), fl, fp)
            R=s.P.f0                                                  # RAW decode — f0[1] IS the f_w channel (decode normalises), never re-clamped
            for k in 1:s.nins
                ci=s.cores[k]; isempty(ci)&&continue
                v=[Float64[D[c][I] for I in ci if isfinite(D[c][I])] for c in 1:3]
                r=[Float64[R[c][I] for I in ci if isfinite(R[c][I])] for c in 1:3]
                (any(isempty,v) || any(isempty,r)) && continue
                # SEM of the ROI MEAN — the quantity fig5 plots. Two corrections vs std(v)/√N:
                #  (a) from the RAW decode, not the TV'd map. TV crushes the within-core scatter but
                #      leaves the ROI mean (and its uncertainty) essentially unchanged, so std of the
                #      smoothed map understates the mean's error by ~5× at the shipped λ. The ROI
                #      mean's error is set by the noise, and the noise is what `r` still carries.
                #  (b) √n_eff, not √N: the noise is correlated (lag-1 ACF ≈ $(round(acf_x[2],digits=2))), so ≈acf_len voxels
                #      buy one independent sample. Dividing by √N would understate it by √acf_len.
                push!(o,(geom=s.geom, t=s.img.comps[k], p=ntuple(c->mean(v[c]),3),
                         sem=ntuple(c->std(r[c])/sqrt(length(r[c])/acf_len),3), nvox=length(v[1])))
            end
            parts[i]=o
        end
        reduce(vcat, parts)                          # parts is index-ordered ⇒ same order as serial
    end
    drois=score_rois()
    @assert length(drois)==length(allrois) "scorer found $(length(drois)) ROIs; cached rois have $(length(allrois))"
    @assert sort([r.t[2] for r in drois])≈sort(tfl_c) "scorer and cached rois disagree on the truth set"
    geomtag=[r.geom for r in drois]
    tfw=[r.t[1] for r in drois]; tfl=[r.t[2] for r in drois]; tfp=[r.t[3] for r in drois]
    pfw=[r.p[1] for r in drois]; pfl=[r.p[2] for r in drois]; pfp=[r.p[3] for r in drois]
    semfw=[r.sem[1] for r in drois]; semfl=[r.sem[2] for r in drois]; semfp=[r.sem[3] for r in drois]
    mw=metrics(tfw,pfw); ml=metrics(tfl,pfl); mp=metrics(tfp,pfp)
    dHU_hi=[abs(mix_hu(pfw[i],pfl[i],pfp[i],EHI)-mix_hu(tfw[i],tfl[i],tfp[i],EHI)) for i in eachindex(tfw)]

    # ── the same estimator, the same geometry, the PHYSIOLOGICAL composition distribution ────────
    # This is the deployment-relevant score; `drois` above is the spanning stress test. Everything
    # downstream reads both, so §8, fig5 and the model TOML cannot disagree about either.
    pdrois=score_rois(PHYSPREP)
    @assert length(pdrois)==length(physrois) "physiological scorer found $(length(pdrois)) ROIs; cached rois have $(length(physrois))"
    @assert sort([r.t[2] for r in pdrois])≈sort([r.fl for r in physrois]) "physiological scorer and cached rois disagree on the truth set"
    pgeomtag=[r.geom for r in pdrois]
    ptfw=[r.t[1] for r in pdrois]; ptfl=[r.t[2] for r in pdrois]; ptfp=[r.t[3] for r in pdrois]
    ppfw=[r.p[1] for r in pdrois]; ppfl=[r.p[2] for r in pdrois]; ppfp=[r.p[3] for r in pdrois]
    psemfw=[r.sem[1] for r in pdrois]; psemfl=[r.sem[2] for r in pdrois]; psemfp=[r.sem[3] for r in pdrois]
    pmw=metrics(ptfw,ppfw); pml=metrics(ptfl,ppfl); pmp=metrics(ptfp,ppfp)
    pdHU_hi=[abs(mix_hu(ppfw[i],ppfl[i],ppfp[i],EHI)-mix_hu(ptfw[i],ptfl[i],ptfp[i],EHI)) for i in eachindex(ptfw)]

    # ── integrated-HU: EXCESS lipid over local muscle; conservation recovers ∫(f_l−bg) without the boundary ──
    const FIXED_MARGIN_PX = 8.0
    IFAT=(1-IFL-0.05,IFL,0.05); FAT_AFF=aff_l(mix_hu(IFAT...,ELO),mix_hu(IFAT...,EHI))   # affine content; vs IFL = decode bias
    integ = NamedTuple[]
    for s in isims
        i_lo=s.hu_lo; i_hi=s.hu_hi; m2=s.m2; r_mm=s.r; rpx=r_mm/RECON_PX_MM; (cx,cy)=label_centroid(m2,ROD0)
        qb(i,j)=[1.0,i-cx,j-cy,(i-cx)^2,(j-cy)^2,(i-cx)*(j-cy)]                          # global quadratic muscle bg (cupping)
        hm=[CartesianIndex(i,j) for i in axes(i_lo,1),j in axes(i_lo,2) if m2[i,j]==0x02 && (i-cx)^2+(j-cy)^2≤(60.0/RECON_PX_MM)^2]
        cg=reduce(vcat,[qb(I[1],I[2])' for I in hm])\[aff_l(Float64(i_lo[I]),Float64(i_hi[I])) for I in hm]
        bgf(i,j)=dot(cg,qb(i,j)); bg0=bgf(cx,cy); truelip=π*r_mm^2*(FAT_AFF-bg0)
        margins=0.0:1.0:16.0; recov=Float64[]
        for mg in margins
            R=rpx+mg; acc=0.0
            for i in axes(i_lo,1), j in axes(i_lo,2)
                (i-cx)^2+(j-cy)^2≤R^2 || continue; (SOFT_HU_LO<i_hi[i,j]<SOFT_HU_HI) || continue
                acc += aff_l(Float64(i_lo[i,j]),Float64(i_hi[i,j])) - bgf(i,j)
            end
            push!(recov, acc*RECON_PX_MM^2)
        end
        bi=findfirst(==(FIXED_MARGIN_PX),margins)
        push!(integ,(r=r_mm,fl=IFL,truelip=truelip,bg=bg0,naivelip=recov[1],intlip=recov[bi],margins=collect(margins),recov=recov))
    end
    # Accuracy (CCC/slope/RMSE), cond(G) and the integrated-HU recovery all live in §8 — this cell
    # reports only what §8 does not: the calibration fit and the noise/feasibility diagnostics.
    Markdown.parse("""
**Calibration** — n=$(length(calrois)) rods, R²(f\\_w surface fit)=**$(round(r2fit(cw,fwc),digits=3))**, inter-energy noise correlation ρ=**$(round(ρ,digits=2))**.

**Out-of-triangle** (spanning set) — $(round(100nvox_out/nvox_all,digits=1))% of per-voxel decodes ($(nvox_out)/$(nvox_all)) land outside the W/L/P simplex, as expected when noise scatters a near-edge composition; they are *not* rectified per-voxel. Only $(nroi_out)/$(length(allrois)) ROI *means* land outside, and those go through the noise-ellipse MLE projection.

**Held-out tests — two composition distributions, one geometry.** Physiological (`draw_wlp`, the Woodard adipose KDE): n=$(length(pdrois)) ($(count(==(:circular),pgeomtag)) circular + $(count(==(:sector),pgeomtag)) sector), true f\\_l spread sd=$(round(pml.sd_t,digits=3)) — the deployment-relevant set. Spanning (`diverse_comps`, uniform over the triangle): n=$(length(drois)) ($(count(==(:circular),geomtag)) circular + $(count(==(:sector),geomtag)) sector), sd=$(round(ml.sd_t,digits=3)) — a stress test, of which at most $(n_span_phys)/$(length(allrois)) ROIs are physiologically plausible — an upper bound, since the test is the *marginal* per-fraction 95% box of `draw_wlp`, a superset of the joint region. Both are scored in §8 through the same delivered estimator: per-voxel decode + σ\\_f Huber-TV at the global λ=$(TV_LAMBDA), simplex=`:$(TV_SIMPLEX)`. The λ(f̂) surface (log₁₀λ = $(round(LM_C[1],digits=2)) + $(round(LM_C[2],digits=2))·f\\_l + $(round(LM_C[3],digits=2))·f\\_p) is fitted and reported in §6.5, not used here.
""")
end

# ╔═╡ aaaa0030-0000-4000-8000-000000000030
# The phantom label map as every downstream figure actually sees it: `map_m2` / `smap_m2`, i.e. the
# 0.4 mm mask nearest-neighbour resampled to the 512² recon grid, mid-slice. Axes are phantom-frame
# mm (not pixels) so the geometry is readable directly; yreversed ⇒ spine down = standard CT view.
# Left: 13 hex-packed circular inserts (calibration + circular test). Right: 16 sector wedges, the
# held-out test geometry. Insert numbers k index `mcomps[k]` / `scomps[k]` — label = ROD0-1+k.
#
# Insert colour is a deliberately neutral "mixture slot", NOT a tissue colour: the inserts are
# `diverse_comps` spanning the whole W/L/P triangle (f_w 0.02–0.83 here — over half are water-
# dominant), so they are not adipose and no tissue colour would be honest. Amber/blue/red are
# reserved for the lipid/water/protein endpoints in fig_decode_triangle_noise. The label map is
# also shared across scans while each scan redraws its own comps, so colour cannot encode
# composition here — see the delivered map (fig3/fig7) for that.
let f=CM.Figure(size=(1320,600))
    x_mm(i)=185.0+(-RECON_FOV_MM/2+RECON_PX_MM/2+(i-1)*RECON_PX_MM)   # recon px → phantom mm (auto-centred on isocentre)
    y_mm(j)=135.0+(-RECON_FOV_MM/2+RECON_PX_MM/2+(j-1)*RECON_PX_MM)
    TIS=(0x00=>("air",CM.RGBf(1.00,1.00,1.00)), 0x01=>("lung",CM.RGBf(0.78,0.86,0.93)),
         0x02=>("muscle",CM.RGBf(0.75,0.44,0.42)), 0x03=>("cortical bone",CM.RGBf(0.93,0.91,0.83)),
         0x04=>("red marrow",CM.RGBf(0.85,0.55,0.58)), 0x05=>("adipose (fat ring)",CM.RGBf(0.97,0.83,0.46)))
    INS=CM.RGBf(0.42,0.38,0.60); cmap=Dict(k=>c for (k,(_,c)) in TIS)
    colorize(m)=[get(cmap,l,INS) for l in m]                          # anything ≥ ROD0 is a WLP insert
    xr=(185.0-RECON_FOV_MM/2,185.0+RECON_FOV_MM/2); yr=(135.0-RECON_FOV_MM/2,135.0+RECON_FOV_MM/2)  # image! wants outer edges
    θ=range(0,2π,200)
    # Circular inserts are compact ⇒ centroid is fine. Sector wedges are annular, so their centroid
    # drifts inward and the inner ring collides at the hub: place those on the wedge bisector at a
    # fixed fraction of the ring, derived from the same constants that build them.
    cpos(k)=(t=label_centroid(map_m2,UInt8(ROD0-1+k)); (x_mm(t[1]),y_mm(t[2])))
    spos(k)=(a=((k-1)%SECT_NANG+0.5)*(2π/SECT_NANG); r=(SECT_R_MM/SECT_NRAD)*((k-1)÷SECT_NANG+0.55); (HC_X+r*cos(a),HC_Y+r*sin(a)))
    for (col,(m,cmps,pos,ttl)) in enumerate(((map_m2,mcomps,cpos,"circular — $(length(mcomps)) hex-packed inserts, ø$(round(2*INS_R,digits=1)) mm"),
                                             (smap_m2,scomps,spos,"sector — $(length(scomps)) wedges, r ≤ $(Int(SECT_R_MM)) mm (held-out)")))
        ax=CM.Axis(f[1,col];aspect=CM.DataAspect(),yreversed=true,xlabel="x (mm)",ylabel=col==1 ? "y (mm)" : "",title=ttl,titlesize=11)
        CM.image!(ax,xr,yr,colorize(m))
        CM.lines!(ax,HC_X.+HEART_R_MM.*cos.(θ),HC_Y.+HEART_R_MM.*sin.(θ);color=:black,linestyle=:dash,linewidth=1.1)
        CM.text!(ax,HC_X+HEART_R_MM+6,HC_Y;text="heart cavity\nr = $(Int(HEART_R_MM)) mm",fontsize=9,align=(:left,:center))
        if col==2                       # wedges share one colour ⇒ draw the lattice or it reads as a solid disc
            for a in 0:SECT_NANG-1
                φ=a*(2π/SECT_NANG); CM.lines!(ax,[HC_X,HC_X+SECT_R_MM*cos(φ)],[HC_Y,HC_Y+SECT_R_MM*sin(φ)];color=(:white,0.8),linewidth=0.8)
            end
            for ri in 1:SECT_NRAD-1
                rr=ri*(SECT_R_MM/SECT_NRAD); CM.lines!(ax,HC_X.+rr.*cos.(θ),HC_Y.+rr.*sin.(θ);color=(:white,0.8),linewidth=0.8)
            end
        end
        for k in 1:length(cmps)
            px,py=pos(k); isnan(px) && continue
            CM.text!(ax,px,py;text=string(k),color=:white,fontsize=9,font=:bold,align=(:center,:center))
        end
    end
    swatch(c)=CM.PolyElement(color=c,strokecolor=CM.RGBf(0.6,0.6,0.6),strokewidth=0.5)   # stroke: air is white-on-white
    els=CM.PolyElement[]; lbls=String[]
    for (k,(n,c)) in TIS; push!(els,swatch(c)); push!(lbls,"$(Int(k)) · $n"); end
    push!(els,swatch(INS)); push!(lbls,"$(ROD0)+ · W/L/P mixture\n        slots (per-scan comps)")
    CM.Legend(f[1,3],els,lbls,"label → material";framevisible=false,labelsize=10,titlesize=10)
    CM.Label(f[0,:],"QRM-thorax phantom label map — 512² recon grid, mid-slice, phantom-frame mm · posterior down · numbers index mcomps/scomps";fontsize=12,font=:bold)
    safe_save(joinpath(ASSET,"fig_phantom_labels.png"),f); f
end

# ╔═╡ aaaa0031-0000-4000-8000-000000000031
# ── Noise measurement + the λ fit, ON CALIBRATION. Nothing here is chosen by how smooth it looks,
# and nothing here touches the held-out scans: §6 fits λ from calibration, this cell shows the work.
begin
    # (1) WHAT distribution? Measure, don't assume. Poisson lives in the PROJECTION domain; each FBP
    # voxel is a filtered weighted sum of ~10³ rays, so the CLT flattens the marginal back to Gaussian.
    # The Poisson origin survives only as the σ(HU) ladder — the variance, not the shape.
    _mom(v)=(m=mean(v);s=std(v);(sd=s,skew=mean(((v.-m)./s).^3),exkurt=mean(((v.-m)./s).^4)-3))
    nz_lo=_mom(res_lo); nz_hi=_mom(res_hi)          # res_* are calibration-rod residuals

    # (2) Is it iid? Measured in §6 (acf_x/acf_y — SURE needs it, so it is computed before SURE runs).

    # (3) The scale check: `den = w + Σ_nbr c`, w = 1/σ_f² (O(10²)), c = λ/max(‖∇f‖,eps) ≤ λ/eps.
    # In a flat region ‖∇f‖ floors at eps, so the 4 neighbours together weigh 4λ/eps against w.
    w_med=median(x for x in CALPREP[1].P.w if isfinite(x))
    tv_pull(lam)=4*(lam/TV_EPS)/w_med               # TV:data leverage in a flat region. ≪1 ⇒ TV is decorative.

    # (4) The λ fit, shown. This is the SAME objective §6 minimised (cal_pv_rmse), evaluated on a grid
    # purely to display the curve golden-section walked — the grid selects nothing.
    LAMS=[0.3,1.0,3.0,5.0,10.0,15.0,20.0,30.0,50.0,100.0]
    cal_curve  = [cal_pv_rmse(l) for l in LAMS]
    cal_mse    = cal_curve.^2                                    # SURE estimates MSE — compare like with like
    # SURE is not re-run here either — §6 records its result. Only the GT curve is live.
    _tag(l)= l==TV_LAMBDA ? " ← **ships**" : ""
    _rows=join(["| $(l) | $(round(cal_curve[i],digits=4)) | $(round(cal_mse[i],digits=5)) |$(_tag(l))"
                for (i,l) in enumerate(LAMS)],"\n")
    _rows *= "\n| **λ(f̂) model** | $(round(_rmse_model,digits=4)) | $(round(_rmse_model^2,digits=5)) | ← fitted, not default (fig 12)"

    # (5) Clamp schedule — also decided on calibration, and by a principle: never rectify per-voxel
    # before averaging (Jensen). The measurement only confirms what §6 already refuses.
    _clamp=[(s=sc, rmse=cal_pv_rmse(TV_LAMBDA;simplex=sc)) for sc in (:each,:once,:never)]

    # (6) HELD-OUT REPORTING ONLY — λ is already fixed. These re-score §8's own ROIs through the same
    # score_rois, sweeping λ, to SHOW the ROI-level consequence. Reading a λ off this table would be
    # exactly the leak this restructure removes, so the fitted λ is marked, not chosen, here.
    roi_stats(lam; prep=TESTPREP, simplex=TV_SIMPLEX) = (d=score_rois(prep; lambda=lam, simplex=simplex);
        (m=[metrics([r.t[c] for r in d],[r.p[c] for r in d]) for c in 1:3], n=length(d)))
    LAMS2=sort(unique(vcat([0.0,3.0,10.0,30.0,100.0],TV_LAMBDA)))
    rs=[roi_stats(l) for l in LAMS2]
    rs_model=roi_stats(:model)                                       # the λ(f̂) rule, held-out (reported)
    i2_ship=findfirst(==(TV_LAMBDA),LAMS2)
    # The λ SWEEP stays on the spanning set (its wider range is where the λ dependence is legible),
    # but the deployment-relevant consequence is the physiological one — so raw-vs-shipped is
    # evaluated there too. Two extra score_rois calls, not a second full sweep.
    rs_p_raw  = roi_stats(0.0;       prep=PHYSPREP)
    rs_p_ship = roi_stats(TV_LAMBDA; prep=PHYSPREP)
    _rows2=join(["| $(l==0 ? "0 (raw)" : string(l)) | $(round(rs[i].m[2].rmse,digits=4)) | $(round(rs[i].m[1].ccc,digits=4)) | $(round(rs[i].m[2].ccc,digits=4)) | $(round(rs[i].m[3].ccc,digits=4)) | $(round(rs[i].m[2].slope,digits=3)) |$(l==TV_LAMBDA ? " ← **ships**" : "")"
                for (i,l) in enumerate(LAMS2)],"\n")
    _rows2 *= "\n| **λ(f̂) model** | $(round(rs_model.m[2].rmse,digits=4)) | $(round(rs_model.m[1].ccc,digits=4)) | $(round(rs_model.m[2].ccc,digits=4)) | $(round(rs_model.m[3].ccc,digits=4)) | $(round(rs_model.m[2].slope,digits=3)) | ← fitted, not default"
    # The truth set is FIXED down this table, so its spread is fixed too and CCC cannot move much:
    # a real degradation hides in CCC's 3rd decimal. RMSE leads; CCC is quoted with its sd once.
    # `_rratio` is the SHIPPED λ vs raw — the quantity §8 and the verdict below actually claim.
    # (It previously read rs_model/rs[1], i.e. the λ(f̂) surface, and was labelled as the shipped λ.)
    _dccc=rs[i2_ship].m[2].ccc-rs[1].m[2].ccc
    _rratio=rs[i2_ship].m[2].rmse/rs[1].m[2].rmse
    _rratio_model=rs_model.m[2].rmse/rs[1].m[2].rmse
    _roi_verdict = _rratio<1.05 ?
        "**ROI-level accuracy is unchanged** (f\\_l RMSE ×$(round(_rratio,digits=2)); the λ(f̂) surface would be ×$(round(_rratio_model,digits=2)))." :
        "that is a **real ROI-level cost: f\\_l RMSE ×$(round(_rratio,digits=2))** ($(round(rs[i2_ship].m[2].rmse,digits=4)) vs $(round(rs[1].m[2].rmse,digits=4))), stated rather than hidden behind CCC — the truth spread is fixed down this table (f\\_l sd $(round(ml.sd_t,digits=3))), so CCC barely moves ($(round(_dccc,digits=4))) while RMSE rises $(round(Int,100*(_rratio-1)))%. The λ(f̂) surface costs ×$(round(_rratio_model,digits=2))."

    Markdown.parse("""
**Noise measured** (calibration rods) — σ($(Int(EHI)) keV)=$(round(nz_hi.sd,digits=1)) HU, skew $(round(nz_hi.skew,digits=2)), excess kurtosis $(round(nz_hi.exkurt,digits=2)) ⇒ **Gaussian marginal**. Poisson is upstream, in the projections; each FBP voxel sums ~10³ rays, so the CLT leaves the Poisson origin visible only as the σ(HU) ladder, not as the shape. Lag-1 ACF = **$(round(acf_x[2],digits=2))** (x) / $(round(acf_y[2],digits=2)) (y) ⇒ **spatially correlated**, ≈$(round(acf_len,digits=1)) voxels per independent sample. Not modelled explicitly: that is a near-constant factor on w (a scan-geometry property, not a per-voxel one), so it rescales w uniformly and the fitted λ absorbs it whole.

**The σ\\_f weight was right; its scale was not.** median w=1/σ\\_f²=$(round(w_med,digits=1)), while `den = w + Σ_nbr λ/max(‖∇f‖,eps)`. At λ=0.05 (the original default) the 4 TV neighbours pulled **$(round(tv_pull(0.05),digits=3))×** the data — the TV was decorative and the "denoised" map was the raw decode. At the fitted λ=$(TV_LAMBDA) they pull $(round(tv_pull(TV_LAMBDA),digits=1))×.

## λ is fitted on calibration; the shipped λ is a model on the composition

**Global λ = $(LAM_GT)** (scalar reference) — golden-section on log₁₀λ ∈ [0.1,100], $(_gold.n) evaluations, minimising **per-voxel RMSE vs GT across the $(length(CALPREP)) calibration thoraxes**. Bracket check (λ/3, λ, λ×3): **$(_uni_ok ? "unimodal ✓" : "NOT unimodal ✗ — golden-section's assumption fails, treat λ as unverified")**. The held-out scans (circular test + sector) are **not** in this objective and never were.

**λ(f̂) is fitted and available, but the SHIPPED default is the global λ.** Measured per (scan, insert) on the calibration thoraxes — $(length(LAMS_FIT))-point log grid over λ ∈ [$(round(LAMS_FIT[1],digits=2)), $(round(Int,LAMS_FIT[end]))] + parabolic refinement, one TV per scan per λ shared by all inserts, **censored optima dropped** ($(_nsat)/$(length(lam_y)) never turned back up inside the bracket) — the surviving optima regress as **log₁₀λ\\* = $(round(LM_C[1],digits=2)) + $(round(LM_C[2],digits=2))·f\\_l + $(round(LM_C[3],digits=2))·f\\_p** (n=$(length(_ylam)), R²=$(round(r2_lam,digits=2))). It beats the global λ on calibration per-voxel RMSE (**$(round(_rmse_model,digits=4)) vs $(round(_rmse_gt,digits=4)), ×$(round(_model_cost,digits=3))**) and loses on the held-out sector (×$(round(_sect_ratio,digits=2))). Pass `lambda=:model` to `deliver`/`score_rois` to use it; §6.5's diagnostic (fig 12) is why it is not the default.

**Whatever moves λ\\*, it is not the noise channel.** σ\\_f is the obvious candidate — it is what the TV weight balances against, and it is the one channel that is a **pure per-voxel composition quantity**, geometry-free by construction. Measured, it is flat: σ\\_f(f\\_l) ∈ [$(round(minimum(_sfl_diag),digits=4)), $(round(maximum(_sfl_diag),digits=4))], a $(round(100*(maximum(_sfl_diag)/minimum(_sfl_diag)-1),digits=1))% spread across the entire composition range, while λ\\* spans a factor of $(round(10^(maximum(_ylam)-minimum(_ylam)),digits=1)). Regressed alone, log σ\\_f explains R² = $(round(_r2_sig,digits=2)) of log₁₀λ\\*; beside the fractions it is t = $(round(_t_sig,digits=2)). So the residual dependence, such as it is, lives in the *bias* channel — the contrast TV imports across a boundary, which is a relation between a voxel and its neighbours, i.e. geometry. §8 carries the full verdict; the short version is that the composition tilt is marginal (f\\_l t = $(round(_tstat[2],digits=1)), R² = $(round(r2_lam,digits=2))) and the objective is nearly flat in λ (fig 12A), so λ\\* is weakly determined before any model is fitted to it.

**λ_GT is also uncomputable on a patient** — it needs truth. So **SURE** (Stein 1981; MC divergence per Ramani, Blu & Unser 2008) is carried alongside as the GT-free **reference**: it infers risk from the noise model alone (σ ladder, decode gradient, image), all of which a real scan has. It does **not** ship. Its job here is to say what a GT-free λ would have cost, and the phantom is the only place that can be measured.

Its probe is drawn **correlated**, not white: our own ACF says lag-1 = $(round(acf_x[2],digits=2)), so the divergence term must be tr(ΣJ), not σ²tr(J). (Textbook white-noise SURE returns a *negative* risk over most of this λ range — impossible for an MSE, and the exact sign the algebra predicts once the noise is correlated. It is not offered as an option.)

| λ | per-voxel RMSE (GT) | true MSE (GT) | |
|---|---|---|---|
$(_rows)

**The SURE reference is a recorded result, not a live computation** (§6, `LAM_SURE`). Re-running it cost ~50 TV solves per execution to re-derive a number that does not ship. Measured on this scanner / keV pair with a **correlated** probe — the textbook white-noise probe returns a *negative* risk here, impossible for an MSE, because the noise is not white (lag-1 ACF $(round(acf_x[2],digits=2))).

**Do not over-read it.** The SURE basin is only ~9% deep, so a one-probe MC argmin is seed noise: re-seeding moved it λ$(LAM_SURE_RANGE[1]) → λ$(LAM_SURE_RANGE[2]) and the cost ×1.23 → ×$(round(_sure_cost,digits=2)). The reference says **"a GT-free rule lands at λ≈$(LAM_SURE_RANGE[1])–$(LAM_SURE_RANGE[2]) and under-smooths vs λ=$(LAM_GT)"** — an order of magnitude, never a number. It is stale if `WLP_PAIR` or the scanner changes; re-derive from git (8bba550 / 89d9153) rather than trusting the constant.

| rule | GT-free? | λ | per-voxel RMSE | vs oracle |
|---|---|---|---|---|
| **GT (ships)** | no — phantom only | **$(LAM_GT)** | $(round(cal_pv_rmse(LAM_GT),digits=4)) | 1.000 |
| SURE (reference) | yes | $(LAM_SURE) | $(round(cal_pv_rmse(LAM_SURE),digits=4)) | ×$(round(_sure_cost,digits=3)) |

**The GT-free rule under-smooths by ~$(round(Int,100*(1-LAM_SURE/LAM_GT)))% of λ and costs ×$(round(_sure_cost,digits=2)) in per-voxel RMSE**, so it is reported, not shipped. The residual gap has two named causes, neither of them a tuning problem: the correlation correction is approximate (a separable Gaussian matched to lag-1, while the true Σ has structure the ACF only summarises), and SURE targets the decode's noiseless output E[y] rather than the true fractions — so it is blind to decode bias, which on this deliberately ill-conditioned keV pair is not small.

**What that means off the phantom.** λ=$(LAM_GT) is supervised by phantom GT and **does not transfer for free**: refit it per scanner/dose on a phantom (the model TOML says so), or make the decode's residual noise-like first — a better-conditioned keV pair, an explicit off-model class for adipose — and only then expect a GT-free rule to close the gap. The value of the reference is precisely that this is measured rather than hoped: on a patient, SURE picking $(LAM_SURE) instead of $(LAM_GT) would have been invisible.

Neither fit ever sees the held-out scans; λ carries no literal.

**Clamp schedule** (also calibration-only; `:each` = project every sweep, `:once` = project the result, `:never` = raw): per-voxel RMSE $(join(["`:$(c.s)` $(round(c.rmse,digits=4))" for c in _clamp], " · ")). The choice is principled before it is measured — rectifying each voxel before averaging is a Jensen bias on any region mean drawn from the map, which is the same thing §6 refuses for the pooled decode. `:$(TV_SIMPLEX)` ships.

## Held-out consequence (reported, not selected)

λ was fixed above. This section shows what the fitted λ does to the region-mean statistics §8 reports — λ=0 is the raw decode fig5 used to report in its place.

**On the physiological set** (n=$(length(pdrois)), true f\\_l sd $(round(pml.sd_t,digits=3)) — the deployment-relevant one): raw decode f\\_l RMSE $(round(rs_p_raw.m[2].rmse,digits=4)) → shipped λ=$(TV_LAMBDA) $(round(rs_p_ship.m[2].rmse,digits=4)) (×$(round(rs_p_ship.m[2].rmse/rs_p_raw.m[2].rmse,digits=2))); CCC $(round(rs_p_raw.m[2].ccc,digits=4)) → $(round(rs_p_ship.m[2].ccc,digits=4)).

The λ sweep below runs on the **spanning** set, whose wider composition range makes the λ dependence easiest to read; the two sets share geometry and estimator, so the sweep's shape carries over and only the level differs. RMSE leads because it is range-independent; the truth spread is constant down the table (f\\_w $(round(mw.sd_t,digits=3)) / f\\_l $(round(ml.sd_t,digits=3)) / f\\_p $(round(mp.sd_t,digits=3))), which is exactly why the CCC columns barely move.

| λ | f\\_l RMSE | f\\_w CCC | f\\_l CCC | f\\_p CCC | f\\_l slope |
|---|---|---|---|---|---|
$(_rows2)

At the shipped global λ=$(TV_LAMBDA), $(_roi_verdict)

**This is the trade, and removing the leak is what exposed it.** The objective above is *per-voxel* RMSE — the map. It is not free at the region level, and it never was: averaging ~$(round(Int,mean(r.nvox for r in drois))) core voxels is already a ≈$(round(Int,sqrt(mean(r.nvox for r in drois))))× denoiser holding the insert boundary as an oracle the delivered map never gets, so TV has almost no variance left to remove there and mostly bias to add. A λ tuned to look good on *this* table would be tuned on held-out data — the exact leak §6 now forbids. So the honest options are: keep the per-voxel objective and accept the region-mean cost quoted above (what ships), or state an explicitly ROI-aware objective **and fit it on calibration too**. What is no longer available is reading a number off this table.

**The map is what TV is for; this table is what proves it did not cheat.**
""")
end

# ╔═╡ aaaa0032-0000-4000-8000-000000000032
# λ side-by-side: raw per-voxel decode vs the FITTED λ, on both geometries. Both panels run the real
# `deliver` path; only λ differs. λ comes from the calibration fit, so this figure follows the data.
# GT sits alongside because "which λ" is settled against truth, not by eye.
begin
    circ_raw = deliver(map_lo,map_hi,map_m2,mcomps; lambda=0.0)
    sect_raw = deliver(smap_lo,smap_hi,smap_m2,scomps; lambda=0.0)
    circ_sur = deliver(map_lo,map_hi,map_m2,mcomps; lambda=LAM_SURE)      # GT-free reference map
    sect_sur = deliver(smap_lo,smap_hi,smap_m2,scomps; lambda=LAM_SURE)
    # circ_mod/sect_mod (λ(f̂) maps) and pv_stats live in the decode cell — the λ(f̂)-vs-global
    # comparison they feed is quoted in §6.5 and the model card, which both run before this figure.
    LROWS=((circ,circ_raw,circ_sur,circ_mod,map_m2,mcomps,CORE_RPX,"circular"),(sect,sect_raw,sect_sur,sect_mod,smap_m2,scomps,7,"sector"))
    let f=CM.Figure(size=(1820,760))
        for (row,(D,R,S,G,m2,comps,rpx,nm)) in enumerate(LROWS)
            hi=findall(!isnan,D.tru[:,:,2]); ci=extrema(getindex.(hi,1)); cj=extrema(getindex.(hi,2)); pad=18
            rI=max(1,ci[1]-pad):min(size(m2,1),ci[2]+pad); rJ=max(1,cj[1]-pad):min(size(m2,2),cj[2]+pad)
            sD=pv_stats(D.rec,m2,comps,rpx); sR=pv_stats(R.rec,m2,comps,rpx); sS=pv_stats(S.rec,m2,comps,rpx); sG=pv_stats(G.rec,m2,comps,rpx)
            _st(st)= st===nothing ? "" : @sprintf("\nper-voxel RMSE %.4f · within-core sd %.4f",st.rmse,st.sd)
            for (col,(img,ttl,st)) in enumerate(((D.tru[rI,rJ,2],"$nm · true f_l",nothing),
                                                 (R.rec[rI,rJ,2],"λ=0 — raw per-voxel decode",sR),
                                                 (S.rec[rI,rJ,2],"λ=$(LAM_SURE) — SURE (GT-free ref)",sS),
                                                 (G.rec[rI,rJ,2],"λ(f̂) model — fitted, NOT default",sG),
                                                 (D.rec[rI,rJ,2],"λ=$(TV_LAMBDA) — global GT λ, ships",sD)))
                ax=CM.Axis(f[row,col];title=ttl*_st(st),titlesize=11,aspect=CM.DataAspect(),yreversed=true)
                CM.hidedecorations!(ax); hm=CM.heatmap!(ax,img;colormap=:jet,colorrange=(0,1))
                (row==1&&col==5) && CM.Colorbar(f[:,6],hm;label="f_l")
            end
        end
        CM.Label(f[0,:],"f_l delivered map — raw decode · SURE's GT-free λ=$(LAM_SURE) (ref) · global GT λ=$(TV_LAMBDA) (ref) · λ(f̂) model (ships: log₁₀λ=$(round(LM_C[1],digits=2))+$(round(LM_C[2],digits=2))f_l+$(round(LM_C[3],digits=2))f_p at the raw decode). σ_f Huber-TV, simplex=:$(TV_SIMPLEX); every λ fitted on CALIBRATION, held-out scans untouched.\nSURE under-smooths: it is what a patient scan could have picked with no phantom, and the phantom is what shows it costs ×$(round(_sure_cost,digits=2)) per-voxel RMSE. The λ(f̂) model runs ×$(round(_model_cost,digits=3)) vs the global λ on the same objective.";fontsize=12,font=:bold)
        safe_save(joinpath(ASSET,"fig10_lambda_compare.png"),f); f
    end
end

# ╔═╡ aaaa0033-0000-4000-8000-000000000033
# Does λ actually depend on the composition? Tested rather than asserted: every calibration
# insert's own optimal λ*, plotted against its true fractions. Panel A is the raw relation (colour
# = f_p, so the second coefficient is visible as a gradient, not just a number); panel B is
# measured vs predicted, which is where R² lives; panel C is the consequence — per-voxel RMSE of
# the two λ rules on BOTH geometries, i.e. where the calibration-fitted surface has to earn its
# win and does not. Censored λ* (× markers) are excluded from the fit; see fig 12 for why.
let f=CM.Figure(size=(1500,470))
        # ── A: λ* vs f_l, coloured by f_p ────────────────────────────────────────────────────
        axA=CM.Axis(f[1,1];xlabel="true f_l",ylabel="log₁₀ λ* (this insert's own optimum)",
            title="λ* falls as lipid rises — real (t=$(round(_tstat[2],digits=1))), but loose",titlesize=11)
        CM.hlines!(axA,[LGL[1],LGL[end]];color=(:black,0.35),linestyle=:dash)
        CM.text!(axA,0.02,LGL[end];text="λ grid edge ($(_nsat)/$(length(lam_y)) censored ⇒ dropped from the fit)",
                 fontsize=8,align=(:left,:top),color=(:black,0.55))
        sc=CM.scatter!(axA,lam_fl[_keep],lam_y[_keep];color=lam_fp[_keep],colormap=:viridis,markersize=11,
                       strokecolor=(:black,0.3),strokewidth=0.5)
        _nsat>0 && CM.scatter!(axA,lam_fl[_sat],lam_y[_sat];color=(:gray,0.5),marker=:xcross,markersize=9)
        gl=range(minimum(lam_fl[_keep]),maximum(lam_fl[_keep]),50)
        for (q,ls) in ((quantile(lam_fp[_keep],0.15),:dot),(median(lam_fp[_keep]),:solid),(quantile(lam_fp[_keep],0.85),:dash))
            CM.lines!(axA,gl,LM_C[1].+LM_C[2].*gl.+LM_C[3]*q;color=:black,linestyle=ls,linewidth=1.4)
        end
        CM.text!(axA,0.98,0.98;text="fit at f_p = 15th / 50th / 85th pct\n(dotted / solid / dashed)",
                 space=:relative,align=(:right,:top),fontsize=8)
        CM.Colorbar(f[1,2],sc;label="true f_p",width=11)
        # ── B: measured vs predicted (where R² lives) ────────────────────────────────────────
        pred=LM_C[1].+LM_C[2].*lam_fl[_keep].+LM_C[3].*lam_fp[_keep]
        lo=min(minimum(pred),minimum(_ylam));hi=max(maximum(pred),maximum(_ylam))
        axB=CM.Axis(f[1,3];xlabel="predicted log₁₀ λ*",ylabel="measured log₁₀ λ*",aspect=CM.DataAspect(),
            limits=(lo,hi,lo,hi),title="the trend is real but loose",titlesize=11)
        CM.lines!(axB,[lo,hi],[lo,hi];color=:gray,linestyle=:dash)
        CM.scatter!(axB,pred,_ylam;color=(:steelblue,0.8),markersize=9)
        CM.text!(axB,0.03,0.97;space=:relative,align=(:left,:top),fontsize=10,
            text=@sprintf("R² = %.2f   n = %d (%d censored dropped)\nc = (%.2f, %.2f, %.2f)\nt(f_l) = %.1f   t(f_p) = %.1f\nσ_f alone: R² = %.2f   (t = %.2f beside f)",
                          r2_lam,length(_ylam),_nsat,LM_C...,_tstat[2],_tstat[3],_r2_sig,_t_sig))
        # ── C: the consequence, on both geometries ──────────────────────────────────────────
        axC=CM.Axis(f[1,4];ylabel="per-voxel RMSE vs GT (f_l)",xticks=(1:2,[p.nm for p in _pv]),
            title="…and it does not transfer in shape",titlesize=11)
        CM.barplot!(axC,collect(1:2).-0.17,[p.global_ for p in _pv];width=0.32,color=:seagreen,label="global λ = $(TV_LAMBDA) (ships)")
        CM.barplot!(axC,collect(1:2).+0.17,[p.model for p in _pv];width=0.32,color=:gray70,label="λ(f̂) model (not default)")
        for (i,p) in enumerate(_pv)
            CM.text!(axC,i,max(p.model,p.global_);text=@sprintf("×%.2f",p.model/p.global_),
                     align=(:center,:bottom),fontsize=11,font=:bold,offset=(0,4))
        end
        CM.axislegend(axC;position=:lt,framevisible=false,labelsize=9)
        CM.Label(f[0,:],"Is λ a function of the material? Measured per calibration insert, then tested on a held-out geometry";fontsize=13,font=:bold)
        safe_save(joinpath(ASSET,"fig11_lambda_vs_composition.png"),f); f
end

# ╔═╡ aaaa0034-0000-4000-8000-000000000034
# ── Can the λ↔material relation be separated from geometry? DIAGNOSTIC ONLY. ──────────────────
# Nothing here feeds the shipped λ: it measures λ* on the SECTOR scans, which are held out, so any
# coefficient fitted with them is disqualified from shipping by the same rule that governs §6.
# It is run to answer a physics question, not to choose an estimator.
#
# Two confounds are separable with the data already simulated:
#  (1) CONTRAST vs COMPOSITION. λ* is set by the bias TV imports across a boundary, which scales
#      with the contrast against the neighbourhood. In this phantom the background is fixed muscle,
#      so an insert's f_l and its contrast-to-background are collinear — "λ depends on material"
#      and "λ depends on contrast" fit the circular data equally well. The 4 calibration scans share
#      one packing but redraw comps, so each insert's NEIGHBOURS change while its position does not:
#      that breaks the collinearity. ΔHU is measured on a 3-px ring outside each insert — observable
#      on any image, no GT, and defined identically for a disc and a wedge.
#  (2) GEOMETRY AS A NUISANCE INTERCEPT. If the composition slope is the same on discs and wedges
#      and only the intercept moves, the material dependence IS geometry-free and the shipped model
#      failed only for want of a per-geometry offset. If the slopes differ, it is not.
begin
    function ring_idx(m2, lab, npx)                      # npx-px shell OUTSIDE a label, both shapes
        idx = findall(==(UInt8(lab)), m2); isempty(idx) && return CartesianIndex{2}[]
        i0,i1 = extrema(getindex.(idx,1)); j0,j1 = extrema(getindex.(idx,2))
        I0 = max(i0-npx,1); I1 = min(i1+npx,size(m2,1)); J0 = max(j0-npx,1); J1 = min(j1+npx,size(m2,2))
        inl = falses(I1-I0+1, J1-J0+1)
        for I in idx; inl[I[1]-I0+1, I[2]-J0+1] = true; end
        cur = copy(inl)
        for _ in 1:npx
            nxt = copy(cur)
            for j in axes(cur,2), i in axes(cur,1)
                cur[i,j] || continue
                for (di,dj) in ((1,0),(-1,0),(0,1),(0,-1))
                    ii,jj = i+di, j+dj
                    (1≤ii≤size(cur,1) && 1≤jj≤size(cur,2)) && (nxt[ii,jj] = true)
                end
            end
            cur = nxt
        end
        out = CartesianIndex{2}[]
        for j in axes(cur,2), i in axes(cur,1)
            (cur[i,j] && !inl[i,j]) && push!(out, CartesianIndex(i+I0-1, j+J0-1))
        end
        out
    end
    const RING_PX = 3
    CIRC_RINGS = [ring_idx(map_m2, ROD0-1+k, RING_PX) for k in 1:NHEART]
    SECT_RINGS = [ring_idx(smap_m2, ROD0-1+k, RING_PX) for k in 1:NSECT]

    # ── λ* on the SECTOR scans, same grid + parabolic refinement as calibration ──────────────
    SECTPREP = [s for s in TESTPREP if s.geom === :sector]
    function sect_insert_rmse(lam)
        out = fill(NaN, length(SECTPREP), NSECT)
        Threads.@threads for i in eachindex(SECTPREP)
            s = SECTPREP[i]
            fl,fp = tv_coupled(s.P.f0[2],s.P.f0[3],s.P.gate; lambda=lam, w=s.P.w)
            F=(map((a,b)-> isnan(a) ? NaN : max(1-a-b, 0.0), fl,fp), fl, fp)
            for k in 1:s.nins
                se=0.0; n=0
                for I in s.cores[k], c in 1:3
                    isfinite(F[c][I]) || continue; se += (F[c][I]-s.img.comps[k][c])^2; n += 1
                end
                n>0 && (out[i,k]=sqrt(se/n))
            end
        end
        out
    end
    _scurves = [sect_insert_rmse(l) for l in LAMS_FIT]
    # ── assemble both geometries: λ*, composition, and the measured ring contrast ────────────
    G_geom=Symbol[]; G_y=Float64[]; G_fl=Float64[]; G_fp=Float64[]; G_dhu=Float64[]
    function _push_set!(preps, curves, nins, rings, tag)
        for i in eachindex(preps), k in 1:nins
            ys = [curves[j][i,k] for j in eachindex(LAMS_FIT)]
            all(isfinite,ys) || continue
            s = preps[i]
            lo = s.img.hu_lo[:,:,_midz(s.img.hu_lo)]
            isempty(rings[k]) && continue
            core = mean(Float64(lo[I]) for I in s.cores[k])
            ring = mean(Float64(lo[I]) for I in rings[k])
            push!(G_geom,tag); push!(G_y,refine_min(ys)); push!(G_dhu,abs(core-ring))
            push!(G_fl, s.img.comps[k][2]); push!(G_fp, s.img.comps[k][3])
        end
    end
    _push_set!(CALPREP,  _lcurves, NHEART, CIRC_RINGS, :circular)
    _push_set!(SECTPREP, _scurves, NSECT,  SECT_RINGS, :sector)
    _isc = G_geom .=== :circular; _iss = .!_isc
    # A λ* on a grid edge is CENSORED, not measured, and every slope drawn through it is a lie.
    # Widening the grid to λ=10³·⁵ did not clear the sector: its objective has no interior
    # minimum, so λ* is not an identified quantity there at all (see the curves in panel A).
    # Pinned points are therefore EXCLUDED from every slope below and counted out loud.
    _pinned = [y ≥ LGL[end]-1e-9 || y ≤ LGL[1]+1e-9 for y in G_y]
    _pin_c = count(_pinned .& _isc); _pin_s = count(_pinned .& _iss)
    _okc = _isc .& .!_pinned; _oks = _iss .& .!_pinned
    # Mean normalized RMSE(λ) per geometry — the direct evidence for "interior optimum or not".
    _curve(curves, n) = (C=[mean(skipmissing([isfinite(cv[i,k]) ? cv[i,k] : missing
                                              for i in axes(cv,1), k in 1:n])) for cv in curves];
                         C ./ minimum(C))
    _curve_c = _curve(_lcurves, NHEART); _curve_s = _curve(_scurves, NSECT)
    _ols(X,y) = (c=X\y; r=y.-X*c; s2=sum(r.^2)/(length(y)-size(X,2)); C=s2*inv(X'X);
                 (c=c, t=c./[sqrt(C[i,i]) for i in 1:size(X,2)], r2=1-sum(r.^2)/sum((y.-mean(y)).^2)))
    _one = ones(length(G_y))
    # (1) contrast vs composition, CIRCULAR only (where the shipped model was fitted)
    Mf  = _ols(hcat(_one[_okc], G_fl[_okc], G_fp[_okc]), G_y[_okc])                    # material only
    Md  = _ols(hcat(_one[_okc], G_dhu[_okc]), G_y[_okc])                               # contrast only
    Mfd = _ols(hcat(_one[_okc], G_fl[_okc], G_fp[_okc], G_dhu[_okc]), G_y[_okc])       # both
    # (2) common-slope test: geometry as a nuisance intercept, then + interaction. Only answerable
    # if BOTH geometries have enough uncensored λ*; otherwise it is reported as not answerable.
    _both_ok = _okc .| _oks
    _testable = count(_oks) ≥ 10
    _d = Float64.(_iss[_both_ok])
    Mgi = _testable ? _ols(hcat(_one[_both_ok], _d, G_fl[_both_ok], G_fp[_both_ok], _d.*G_fl[_both_ok]),
                           G_y[_both_ok]) : nothing
    _slope_c = _ols(hcat(_one[_okc], G_fl[_okc]), G_y[_okc])
    _slope_s = count(_oks) ≥ 3 ? _ols(hcat(_one[_oks], G_fl[_oks]), G_y[_oks]) : nothing
    let f=CM.Figure(size=(1500,470))
        # ── A: is there an optimum at all? The objective itself, per geometry. ───────────────
        axA=CM.Axis(f[1,1];xlabel="λ",ylabel="per-voxel RMSE / its own minimum",xscale=log10,
            titlesize=11,title="λ* exists only where the objective turns back up")
        CM.lines!(axA,LAMS_FIT,_curve_c;color=:steelblue,linewidth=2.5,label="circular (ø$(round(2*INS_R,digits=1)) mm discs)")
        CM.lines!(axA,LAMS_FIT,_curve_s;color=:darkorange,linewidth=2.5,label="sector (r ≤ $(Int(SECT_R_MM)) mm wedges)")
        CM.scatter!(axA,[LAMS_FIT[argmin(_curve_c)]],[minimum(_curve_c)];color=:steelblue,markersize=12)
        CM.vlines!(axA,[TV_LAMBDA];color=(:black,0.35),linestyle=:dash)
        CM.text!(axA,TV_LAMBDA,1.0;text=" global λ",fontsize=8,align=(:left,:bottom),color=(:black,0.6))
        CM.axislegend(axA;position=:rt,framevisible=false,labelsize=9)
        CM.text!(axA,0.03,0.03;space=:relative,align=(:left,:bottom),fontsize=9,
            text=@sprintf("censored λ* (pinned at a grid edge):\n  circular %d/%d    sector %d/%d",
                          _pin_c,count(_isc),_pin_s,count(_iss)))
        # ── B: the common-slope test, uncensored points only ────────────────────────────────
        axB=CM.Axis(f[1,2];xlabel="true f_l",ylabel="log₁₀ λ*",titlesize=11,
            title="same slope on both shapes? (geometry = intercept)")
        for (m,tag,col) in ((_okc,"circular (uncensored)",:steelblue),(_oks,"sector (uncensored)",:darkorange))
            count(m)==0 && continue
            CM.scatter!(axB,G_fl[m],G_y[m];color=(col,0.75),markersize=9,label=tag)
            count(m)≥3 || continue
            s=_ols(hcat(ones(count(m)),G_fl[m]),G_y[m]); g=range(extrema(G_fl[m])...,20)
            CM.lines!(axB,g,s.c[1].+s.c[2].*g;color=col,linewidth=2)
        end
        count(_pinned)>0 && CM.scatter!(axB,G_fl[_pinned],G_y[_pinned];color=(:gray,0.45),marker=:xcross,
                                        markersize=8,label="censored (excluded)")
        CM.axislegend(axB;position=:lb,framevisible=false,labelsize=8)
        CM.text!(axB,0.98,0.98;space=:relative,align=(:right,:top),fontsize=9,
            text = _testable ?
                @sprintf("slope: circular %+.2f   sector %+.2f\ninteraction t = %+.2f",
                         _slope_c.c[2], _slope_s === nothing ? NaN : _slope_s.c[2], Mgi.t[5]) :
                @sprintf("slope: circular %+.2f (t %+.2f)\nsector NOT ANSWERABLE — only %d/%d\nuncensored λ*, so no common-slope test",
                         _slope_c.c[2], _slope_c.t[2], count(_oks), count(_iss)))
        # ── C: material or contrast? (they are collinear by construction here) ──────────────
        axC=CM.Axis(f[1,3];xlabel="true f_l",ylabel="|ΔHU| to the 3-px ring outside",titlesize=11,
            title="the confound: material and contrast are the same axis")
        for (m,tag,col) in ((_isc,"circular",:steelblue),(_iss,"sector",:darkorange))
            CM.scatter!(axC,G_fl[m],G_dhu[m];color=(col,0.75),markersize=9,label=tag)
        end
        CM.axislegend(axC;position=:lb,framevisible=false,labelsize=9)
        CM.text!(axC,0.98,0.98;space=:relative,align=(:right,:top),fontsize=9,
            text=@sprintf("corr(f_l, |ΔHU|)  circular %+.2f · sector %+.2f\n\ncircular λ* regression (uncensored, n=%d):\n  f_l only     R² %.2f\n  |ΔHU| only   R² %.2f\n  both         R² %.2f\n  t(f_l|ΔHU) %+.2f   t(ΔHU|f_l) %+.2f",
                          cor(G_fl[_isc],G_dhu[_isc]), cor(G_fl[_iss],G_dhu[_iss]),
                          count(_okc), Mf.r2, Md.r2, Mfd.r2, Mfd.t[2], Mfd.t[4]))
        CM.Label(f[0,:],"Can λ↔material be separated from λ↔geometry? — DIAGNOSTIC (uses held-out sector λ*, so it cannot choose the shipped λ)";fontsize=12,font=:bold)
        safe_save(joinpath(ASSET,"fig12_lambda_material_vs_geometry.png"),f); f
    end
end

# ╔═╡ aaaa0026-0000-4000-8000-000000000026
# Portable model snapshot — dumps the fitted surface + noise + gate + calibration table to
# wlp_model_<pair>.toml (stdlib TOML, no BasisSimulator), so the model can be applied outside
# this notebook. In-notebook, the `wlp_apply` cell below consumes the same coefficients live.
# The cal table (ROI means/stds + true fractions) lets a new chain refit the same recipe.
begin
    import TOML
    const MODEL_TOML = joinpath(@__DIR__, "wlp_model_$(PTAG).toml")
    open(MODEL_TOML, "w") do io
        TOML.print(io, Dict(
            "pair" => Dict("E_low_keV"=>ELO, "E_high_keV"=>EHI),
            "endpoints_hu" => Dict("water"=>collect(PW), "lipid"=>collect(PL), "protein"=>collect(PP)),
            "poly2" => Dict("basis"=>"[1, hLow, hHigh, hLow^2, hHigh^2, hLow*hHigh] -> (fw,fl,fp), normalized by sum",
                "cw"=>cw, "cl"=>cl, "cp"=>cp, "cl_affine"=>cl_aff),
            "noise" => Dict("sigma_quad_low"=>sc_lo, "sigma_quad_high"=>sc_hi, "rho"=>ρ,
                "Sigma_hu"=>[collect(Σhu[i,:]) for i in 1:2], "bias_hu"=>bias_hu),
            "gate" => Dict("soft_hu_lo"=>SOFT_HU_LO, "soft_hu_hi"=>SOFT_HU_HI),
            # TV belongs in the snapshot: wlp_apply denoises by default, so a consumer without these
            # reproduces a different map. λ is weighed against w=1/σ_f², hence O(10), not O(0.01).
            "tv" => Dict("lambda"=>TV_LAMBDA, "iters"=>TV_ITERS, "eps"=>TV_EPS, "simplex"=>String(TV_SIMPLEX),
                "form"=>"coupled Huber-TV on (f_l,f_p); den = w + Σ_nbr λ/max(‖∇f‖,eps), w = 1/σ_f²",
                "simplex_note"=>"project onto {f≥0, f_l+f_p≤1} ONCE on the result, never per sweep: per-sweep rectification is a Jensen bias on any region mean drawn from the map",
                "lambda_rule"=>"gt_supervised scalar; lambda_model is fitted and carried but NOT the default (see lambda_model.default and .verdict)",
                "lambda_selected_by"=>"golden-section on log10(lambda) in [0.1,100], minimising per-voxel RMSE vs GT over the $(length(CALPREP)) CALIBRATION thoraxes only; held-out circular/sector scans never enter the objective",
                "lambda_sure_reference"=>LAM_SURE,      # GT-free reference, NOT shipped
                "lambda_sure_cost"=>_sure_cost,         # x oracle per-voxel RMSE if SURE's lambda were used
                "lambda_model"=>Dict(                   # ← what SHIPS: λ as a model on the composition
                    "form"=>"log10(lambda) = c0 + c1*fl + c2*fp, evaluated per voxel at the raw poly2 decode clamped onto the simplex (fl to [0,1], fp to [0,1-fl]); clamp log10(lambda) to log10_clamp",
                    "coeff"=>LM_C, "log10_clamp"=>[LGL[1], LGL[end]],
                    "rule"=>"per-(scan,insert) argmin of per-voxel RMSE vs GT on a $(length(LAMS_FIT))-point log grid + parabolic refinement, $(length(CALPREP)) CALIBRATION thoraxes only; LS regression of log10(lambda*) on (fl,fp)",
                    "default"=>LAMBDA_MODEL_SHIPS,      # consumers read this; false ⇒ use the scalar
                    "n"=>length(_ylam), "r2"=>r2_lam, "n_censored_dropped"=>_nsat,
                    "t_stats"=>_tstat, "coeff_se"=>_lam_se,
                    "cal_rmse_vs_global"=>_model_cost,  # <1: the model beats the global lambda on calibration
                    # THE CAVEAT, carried with the coefficients so a consumer cannot miss it:
                    "heldout_shape_rmse_vs_global"=>_sect_ratio,
                    "sigma_f_r2"=>_r2_sig, "sigma_f_t_given_fractions"=>_t_sig,
                    "verdict"=>"NOT the default; the scalar lambda ships. The composition tilt is MARGINAL once censored optima are dropped: t(fl)=$(round(_tstat[2],digits=1)), t(fp)=$(round(_tstat[3],digits=1)), R2=$(round(r2_lam,digits=2)) on n=$(length(_ylam)) ($(_nsat) dropped). It is not the noise channel (sigma_f varies only $(round(100*(maximum(_sfl_diag)/minimum(_sfl_diag)-1),digits=1))% across the composition range: R2=$(round(_r2_sig,digits=2)) alone, t=$(round(_t_sig,digits=2)) beside the fractions) and not cleanly the contrast channel either (|dHU| to the surrounding ring: R2=$(round(Md.r2,digits=2)) alone; with f_l neither survives, they are collinear at r=$(round(cor(G_fl[_isc],G_dhu[_isc]),digits=2)) because the background is fixed muscle). Root cause: the objective is nearly FLAT in lambda beyond ~30, and on the sector geometry it never turns back up at all ($(_pin_s)/$(count(_iss)) wedges pin at the grid top), so lambda* is a property of the REGION more than of the material. Delivered effect is correspondingly small: x$(round(_pv[1].model/_pv[1].global_,digits=2)) per-voxel RMSE on the calibration geometry, x$(round(_sect_ratio,digits=2)) on the held-out sector. Set default=true only with evidence from YOUR geometry.",
                    "insert_fl"=>lam_fl, "insert_fp"=>lam_fp, "insert_log10_lambda_star"=>lam_y,
                    "insert_censored"=>_sat, "insert_sigma_fl"=>_sfl_diag),
                "lambda_transfers"=>"The lambda_model FORM transfers (lambda is evaluated at the observable decode, no GT at deployment), but its coefficients — like the scalar lambda — are supervised by THIS chain's phantom GT: refit both on a phantom for a new scanner/dose (insert_fl/fp/log10_lambda_star show the recipe). GT-free MC-SURE (correlated probe — the noise is not white, lag-1 ACF $(round(acf_x[2],digits=2))) was MEASURED as a reference: it picks lambda=$(LAM_SURE) vs $(LAM_GT) and costs x$(round(_sure_cost,digits=3)) per-voxel RMSE, so it is reported, not shipped."),
            "provenance" => Dict("source"=>"wlp_decomposition.jl",
                "chain"=>"80/140kVp EICT (:dd_fast) -> Cong water/iodine -> FBP $(RECON_N)px/$(Int(RECON_FOV_MM))mm -> VMI $(PTAG) keV; stadium QRM-thorax",
                "cal_n"=>length(calrois), "r2_fw_fit"=>r2fit(cw,fwc),
                # Both held-out sets, scored through the delivered estimator (TV included) — the same
                # numbers as §8 and fig5. `phys_*` is the DEPLOYMENT-relevant set (draw_wlp, Woodard
                # adipose KDE); `test_*` keeps its existing meaning, the spanning stress set
                # (diverse_comps, uniform over the triangle). CCC is a function of the truth spread,
                # so each set carries its own sd_true — a consumer must compare RMSE, not CCC.
                "phys_set"=>"draw_wlp (Woodard-1986 adipose KDE) — physiological range, HEADLINE",
                "phys_n"=>length(pdrois),
                "phys_ccc"=>[pmw.ccc, pml.ccc, pmp.ccc], "phys_rmse"=>[pmw.rmse, pml.rmse, pmp.rmse],
                "phys_slope"=>[pmw.slope, pml.slope, pmp.slope], "phys_sd_true"=>[pmw.sd_t, pml.sd_t, pmp.sd_t],
                "test_set"=>"diverse_comps (uniform over the W/L/P triangle) — spanning STRESS TEST; its CCC is spread-inflated",
                "test_n"=>length(drois),
                "test_ccc"=>[mw.ccc, ml.ccc, mp.ccc], "test_rmse"=>[mw.rmse, ml.rmse, mp.rmse],
                "test_slope"=>[mw.slope, ml.slope, mp.slope], "test_sd_true"=>[mw.sd_t, ml.sd_t, mp.sd_t],
                "test_n_physiologically_plausible"=>n_span_phys),
            "calibration_table" => Dict("fw"=>fwc, "fl"=>flc, "fp"=>fpc,
                "hu_low_mean"=>m_lo_cal, "hu_high_mean"=>m_hi_cal,
                "hu_low_std"=>[r.s_lo for r in calrois], "hu_high_std"=>[r.s_hi for r in calrois],
                "n_vox"=>[length(r.v_lo) for r in calrois]),
        ))
    end
    Markdown.parse("**Model snapshot** → `$(basename(MODEL_TOML))` (poly2 surface + noise + gate + calibration table; applied live by the `wlp_apply` cell below).")
end

# ╔═╡ aaaa0027-0000-4000-8000-000000000027
# One-click product: apply the fitted model to ANY co-registered VMI pair from the same 70/150-keV
# chain → (f_w, f_l, f_p) maps. No external file, no re-fit — the model IS the live fitted globals
# (cw,cl,cp,cl_aff, sc_lo,sc_hi, ρ, the soft-tissue gate); this reuses the delivered-map pipeline
# (fullfield · sigma_f_weight · tv_coupled) verbatim, so the product and the validation share one method.
begin
    # tv=true → boundary-agnostic delivered map (2D slice); tv=false → raw per-voxel decode (any dim).
    # lambda=:model swaps in the λ(f̂) surface (per-voxel λ at the raw decode); the default is the
    # global λ, because the surface fails its held-out geometry test (§6.5, fig 12).
    function wlp_apply(vmi_low, vmi_high; tv=true, lambda=TV_LAMBDA)
        fw, fl, fp = fullfield(vmi_low, vmi_high)
        tv || return (fw, fl, fp)
        gate = .!isnan.(fl); w = sigma_f_weight(vmi_low, vmi_high)
        lam = lambda === :model ? lambda_map((fw, fl, fp)) : lambda
        fl_tv, fp_tv = tv_coupled(fl, fp, gate; lambda=lam, w=w)
        fw_tv = fw_closure(fl_tv, fp_tv)
        (fw_tv, fl_tv, fp_tv)
    end
    let  # invariant: on the cached delivered-map slice, wlp_apply must reproduce the notebook's delivered map
        fw, fl, fp = wlp_apply(map_lo, map_hi)
        @assert isequal(cat(fw, fl, fp; dims=3), recmap) "wlp_apply must reproduce the delivered map"
        ng = count(!isnan, fl); lo, hi = extrema(filter(!isnan, fl))
        Markdown.parse("**One-click apply** — `fw, fl, fp = wlp_apply(vmi_low, vmi_high)` on a co-registered $(Int(ELO))/$(Int(EHI)) keV VMI pair. Reproduces the delivered map bit-for-bit on the cached slice: $ng gated voxels, f_l ∈ [$(round(lo,digits=2)), $(round(hi,digits=2))].")
    end
end

# ╔═╡ aaaa0028-0000-4000-8000-000000000028
# Raw export: dump every CT scan as an ImageJ-openable .raw (full 512×512×3 z-stack), grouped by role
# into data/recon/{calibration,test}/, with per-label truth in label_comps.csv. Reuses the LIVE sim
# arrays (no .jls re-read). Column-major Float32/UInt8, little-endian, NOT dim2-reversed (figures use
# yreversed=true ⇒ ImageJ row 0 = top). Circular sims share the calibration label stack.
let
    RECON = joinpath(@__DIR__, "data", "recon")
    dims3(M) = "$(size(M,1))x$(size(M,2))x$(size(M,3))"
    wf32(dir, base, kev, M) = write(joinpath(dir, "$(base)_vmi$(kev)keV_$(dims3(M))_float32.raw"), Array{Float32}(M))
    wu8(dir, base, M)       = write(joinpath(dir, "$(base)_$(dims3(M))_uint8.raw"), Array{UInt8}(M))
    scan(dir, base, h_lo, h_hi) = (wf32(dir, base, Int(ELO), h_lo); wf32(dir, base, Int(EHI), h_hi))
    comps_csv(dir, rows) = open(joinpath(dir, "label_comps.csv"), "w") do io
        println(io, "scan,label,f_water,f_lipid,f_protein")
        for (name, comps) in rows, (k, c) in enumerate(comps)
            @printf(io, "%s,%d,%.4f,%.4f,%.4f\n", name, ROD0 - 1 + k, c[1], c[2], c[3])
        end
    end
    rm(RECON; recursive=true, force=true)
    CAL = joinpath(RECON, "calibration"); TST = joinpath(RECON, "test"); mkpath(CAL); mkpath(TST)
    NZ = size(map_hi_v, 3)
    crows = Tuple{String,Any}[]
    for (i, s) in enumerate(calsims); scan(CAL, "noise_sim$i", s.hu_lo, s.hu_hi); push!(crows, ("noise_sim$i", s.comps)); end
    scan(CAL, "deliveredmap", map_lo_v, map_hi_v); push!(crows, ("deliveredmap", mcomps))
    wu8(CAL, "labels", repeat(map_m2, 1, 1, NZ)); comps_csv(CAL, crows)
    trows = Tuple{String,Any}[]
    for (i, s) in enumerate(testsims); scan(TST, "circular_sim$i", s.hu_lo, s.hu_hi); push!(trows, ("circular_sim$i", s.comps)); end
    for (i, s) in enumerate(sectsims); scan(TST, "sector_sim$i", s.hu_lo, s.hu_hi); push!(trows, ("sector_sim$i", s.comps)); end
    scan(TST, "sector_deliveredmap", smap_lo_v, smap_hi_v); push!(trows, ("sector_deliveredmap", scomps))
    wu8(TST, "labels_circular", repeat(map_m2, 1, 1, NZ)); wu8(TST, "labels_sector", repeat(smap_m2, 1, 1, NZ)); comps_csv(TST, trows)
    p = joinpath(CAL, "noise_sim1_vmi$(Int(ELO))keV_512x512x$(NZ)_float32.raw")   # byte-layout round-trip
    @assert reshape(reinterpret(Float32, read(p)), 512, 512, NZ) == Array{Float32}(calsims[1].hu_lo) "raw round-trip mismatch — byte layout wrong"
    write(joinpath(RECON, "README_imagej.txt"), """
ImageJ → File → Import → Raw…
  Image type       = 32-bit Real  (*_float32.raw)   |   8-bit  (*_labels*_uint8.raw)
  Width = nx, Height = ny, Number of images = nz (= $(NZ))   ·   ☑ Little-endian byte order
Column-major, NOT dim2-reversed (notebook figures use yreversed=true ⇒ ImageJ row 0 = top).
calibration/: noise_sim1..$(length(calsims)) + deliveredmap ; labels = shared insert stack (8..20).
test/:  the SPANNING composition set (diverse_comps) only —
        circular_sim1..$(length(testsims)) · sector_sim1..$(length(sectsims)) + sector_deliveredmap
        labels_circular (8..20) · labels_sector (8..23).
        The PHYSIOLOGICAL set (draw_wlp) shares this geometry and these label stacks; it lives only in
        data/wlp_phys_cache_$(PTAG).jls and is not exported as raw, to keep this folder small.
VMI keV pair: $(Int(ELO)) / $(Int(EHI)).  label_comps.csv (per folder) → each scan's per-label
(f_water, f_lipid, f_protein) ground truth.
""")
    Markdown.parse("**Raws exported** → `data/recon/` — calibration: $(2*(length(calsims)+1)) scans, test (spanning set only): $(2*(length(testsims)+length(sectsims)+1)) scans (ImageJ 32-bit, little-endian, $(NZ)-slice stacks). The physiological set stays in its `.jls` cache. Layout in `README_imagej.txt`.")
end

# ╔═╡ aaaa0015-0000-4000-8000-000000000015
md"## 7 · Figures"

# ╔═╡ aaaa0016-0000-4000-8000-000000000016
# Barycentric triangle + noise-ellipse MLE, in ONE figure: Panel A = the full W/L/P sliver
# (every test voxel, coloured by whether its raw decode is feasible); Panel B = a zoom on the
# water–lipid corner showing the Σ noise ellipse and the out-of-triangle ROI means projected
# back onto the triangle in the Mahalanobis (Σ⁻¹) metric. Rebuilds from the decode-cell globals.
let
    # ── per-voxel HU + feasibility across all scored ROIs (circular + sector) ──
    HUx=Float64[]; HUy=Float64[]; feas=Bool[]
    for r in allrois, j in eachindex(r.v_lo)
        d=decode(r.v_lo[j],r.v_hi[j]); push!(HUx,r.v_lo[j]); push!(HUy,r.v_hi[j]); push!(feas, all(d.≥-1e-9))
    end
    stride=max(1,length(HUx)÷5000); ss=1:stride:length(HUx)                       # deterministic thin for plotting
    fin=[i for i in ss if feas[i]]; fout=[i for i in ss if !feas[i]]
    pv_out=100*count(!,feas)/length(feas)
    rmx=[r.m_lo for r in allrois]; rmy=[r.m_hi for r in allrois]
    rout=findall(any(decode(r.m_lo,r.m_hi).<-1e-6) for r in allrois)                 # ROI means outside the simplex
    condG=cond(Gmat); s70v=sqrt(Σhu[1,1]); s150v=sqrt(Σhu[2,2])
    CIN=CM.RGBf(0.353,0.655,0.353); COUT=CM.RGBf(0.557,0.373,0.659)                # feasible / infeasible
    CWv=CM.RGBf(0.231,0.459,0.690); CLv=CM.RGBf(0.910,0.639,0.239); CPv=CM.RGBf(0.757,0.267,0.235)
    zx0,zx1,zy0,zy1=-125.0,20.0,-95.0,15.0                                          # zoom window (water–lipid corner)

    f=CM.Figure(size=(1180,520))
    # ── Panel A: the whole triangle (equal aspect ⇒ the sliver is honest) ──
    axA=CM.Axis(f[1,1];xlabel="HU @ $(Int(ELO)) keV",ylabel="HU @ $(Int(EHI)) keV",
                title="The W/L/P triangle is a sliver (cond G = $(round(condG,digits=1)))",aspect=CM.DataAspect())
    CM.poly!(axA,[CM.Point2f(PW...),CM.Point2f(PL...),CM.Point2f(PP...)];color=(:gray,0.10),strokecolor=(:black,0.45),strokewidth=1.2)
    CM.scatter!(axA,HUx[fin],HUy[fin];color=(CIN,0.30),markersize=3,label="decode inside")
    CM.scatter!(axA,HUx[fout],HUy[fout];color=(COUT,0.35),markersize=3,label="decode outside ($(round(pv_out,digits=1))%)")
    for (p,c,t) in ((PW,CWv,"water"),(PL,CLv,"lipid"),(PP,CPv,"protein"))
        CM.scatter!(axA,[p[1]],[p[2]];color=c,markersize=13,strokecolor=:white,strokewidth=1.2)
        CM.text!(axA,p[1],p[2];text=t,fontsize=11,color=c,font=:bold,align=(:left,:bottom))
    end
    CM.lines!(axA,[zx0,zx1,zx1,zx0,zx0],[zy0,zy0,zy1,zy1,zy0];color=(:black,0.6),linestyle=:dash,linewidth=1.0)
    CM.text!(axA,zx1,zy1;text="B",fontsize=11,font=:bold,color=(:black,0.7),align=(:left,:bottom))
    CM.axislegend(axA;position=:lt,framevisible=false,labelsize=9)
    # ── Panel B: zoom on the water–lipid corner + noise ellipse + MLE projections ──
    axB=CM.Axis(f[1,2];xlabel="HU @ $(Int(ELO)) keV",ylabel="HU @ $(Int(EHI)) keV",
                title="Out-of-triangle ROI means → Σ⁻¹ (Mahalanobis) MLE projection",limits=(zx0,zx1,zy0,10.0))
    CM.poly!(axB,[CM.Point2f(PW...),CM.Point2f(PL...),CM.Point2f(PP...)];color=(:gray,0.10),strokecolor=(:black,0.45),strokewidth=1.2)
    inz=[i for i in 1:length(HUx) if zx0≤HUx[i]≤zx1 && zy0≤HUy[i]≤zy1]
    inz=inz[1:max(1,length(inz)÷4000):end]
    CM.scatter!(axB,HUx[[i for i in inz if feas[i]]],HUy[[i for i in inz if feas[i]]];color=(CIN,0.22),markersize=3)
    CM.scatter!(axB,HUx[[i for i in inz if !feas[i]]],HUy[[i for i in inz if !feas[i]]];color=(COUT,0.26),markersize=3)
    ev=eigen(Σhu); anchor=[-84.0,-55.0]                                            # ellipse in empty space below the cloud
    for k in (1.0,2.0)
        pts=[anchor.+k.*(sqrt(ev.values[1])*cos(τ).*ev.vectors[:,1].+sqrt(ev.values[2])*sin(τ).*ev.vectors[:,2]) for τ in range(0,2π,length=140)]
        CM.lines!(axB,first.(pts),last.(pts);color=:black,linewidth=(k==1.0 ? 1.6 : 1.0),linestyle=(k==1.0 ? :solid : :dash))
    end
    CM.scatter!(axB,[anchor[1]],[anchor[2]];color=:black,markersize=5)
    CM.text!(axB,anchor[1],anchor[2]-7;text="noise Σ  (σ₇₀=$(round(s70v,digits=1)), σ₁₅₀=$(round(s150v,digits=1)), ρ=$(round(ρ,digits=2)))\n1σ / 2σ contours",fontsize=8,align=(:center,:top))
    for i in rout                                                                  # measured mean → feasible edge point
        θ=Gmat\([rmx[i],rmy[i]].-bias_hu); (fl,fp)=proj_simplex((θ[1],θ[2])); hp=Gmat*[fl,fp]
        CM.lines!(axB,[rmx[i],hp[1]],[rmy[i],hp[2]];color=COUT,linewidth=1.3)
        CM.scatter!(axB,[hp[1]],[hp[2]];marker=:utriangle,color=COUT,markersize=8)
    end
    CM.scatter!(axB,rmx[rout],rmy[rout];color=COUT,markersize=10,strokecolor=:white,strokewidth=0.9)
    CM.scatter!(axB,[rmx[i] for i in 1:length(rmx) if !(i in rout)],[rmy[i] for i in 1:length(rmy) if !(i in rout)];color=(CIN,0.6),markersize=7)
    for (p,c,t) in ((PW,CWv,"water"),(PL,CLv,"lipid")); CM.scatter!(axB,[p[1]],[p[2]];color=c,markersize=13,strokecolor=:white,strokewidth=1.2); CM.text!(axB,p[1],p[2];text=t,fontsize=11,color=c,font=:bold,align=(:left,:bottom)); end
    CM.Label(f[0,:],"Decomposition triangle + noise model (SPANNING set — the widest composition range simulated): $(round(pv_out,digits=1))% of voxels decode outside the simplex under noise (96% within 2σ); only $(length(rout))/$(length(allrois)) ROI means need the pooled MLE projection";fontsize=12,font=:bold)
    safe_save(joinpath(ASSET,"fig_decode_triangle_noise.png"),f); f
end

# ╔═╡ aaaa0017-0000-4000-8000-000000000017
let f=CM.Figure(size=(1050,460))
    ax=CM.Axis(f[1,1];xlabel="HU",ylabel="σ (HU)",title="σ(HU) per energy — convex-quadratic")
    for (hu,sg,cc,e,col) in ((m_lo_cal,[r.s_lo for r in calrois],sc_lo,ELO,:tomato),(m_hi_cal,[r.s_hi for r in calrois],sc_hi,EHI,:royalblue))
        CM.scatter!(ax,hu,sg;color=col,markersize=8,label="$(Int(e)) keV"); g=range(minimum(hu),maximum(hu),100); CM.lines!(ax,g,quad_sigma.(Ref(cc),g);color=col)
    end
    CM.axislegend(ax;position=:rt)
    ax2=CM.Axis(f[1,2];xlabel="resid HU$(Int(ELO))",ylabel="resid HU$(Int(EHI))",title="inter-energy ρ=$(round(ρ,digits=2))")
    idx=rand(1:length(res_lo),min(3000,length(res_lo))); CM.scatter!(ax2,res_lo[idx],res_hi[idx];markersize=3,color=(:purple,0.3))
    safe_save(joinpath(ASSET,"fig2_noise.png"),f); f
end

# ╔═╡ aaaa0018-0000-4000-8000-000000000018
let f=CM.Figure(size=(1520,430))
    ax=CM.Axis(f[1,1];title="VMI $(Int(EHI)) keV",aspect=CM.DataAspect(),yreversed=true); CM.hidedecorations!(ax); CM.heatmap!(ax,map_hi;colormap=:grays,colorrange=(-200,300))
    for (col,(img,ttl)) in enumerate(((recmap[:,:,1],"f_w"),(recmap[:,:,2],"f_l"),(recmap[:,:,3],"f_p")))
        ax2=CM.Axis(f[1,col+1];title=ttl,aspect=CM.DataAspect(),yreversed=true); CM.hidedecorations!(ax2); CM.heatmap!(ax2,img;colormap=:jet,colorrange=(0,1))
    end
    CM.Colorbar(f[1,5];colormap=:jet,colorrange=(0,1),label="volume fraction")
    CM.Label(f[0,:],"Delivered map — per-voxel decode + σ_f-weighted Huber-TV (λ=$(TV_LAMBDA), simplex=:$(TV_SIMPLEX)), boundary-agnostic (lung & bone HU-gated out)";fontsize=13,font=:bold)
    safe_save(joinpath(ASSET,"fig3_delivered_map.png"),f); f
end

# ╔═╡ aaaa0022-0000-4000-8000-000000000022
let f=CM.Figure(size=(1520,430))
    ax=CM.Axis(f[1,1];title="VMI $(Int(EHI)) keV (sector)",aspect=CM.DataAspect(),yreversed=true); CM.hidedecorations!(ax); CM.heatmap!(ax,smap_hi;colormap=:grays,colorrange=(-200,300))
    for (col,(img,ttl)) in enumerate(((sect.rec[:,:,1],"f_w"),(sect.rec[:,:,2],"f_l"),(sect.rec[:,:,3],"f_p")))
        ax2=CM.Axis(f[1,col+1];title=ttl,aspect=CM.DataAspect(),yreversed=true); CM.hidedecorations!(ax2); CM.heatmap!(ax2,img;colormap=:jet,colorrange=(0,1))
    end
    CM.Colorbar(f[1,5];colormap=:jet,colorrange=(0,1),label="volume fraction")
    CM.Label(f[0,:],"Delivered map — sector validation phantom (per-voxel decode + σ_f Huber-TV λ=$(TV_LAMBDA), simplex=:$(TV_SIMPLEX), boundary-agnostic)";fontsize=13,font=:bold)
    safe_save(joinpath(ASSET,"fig7_delivered_map_sector.png"),f); f
end

# ╔═╡ aaaa0019-0000-4000-8000-000000000019
let f=CM.Figure(size=(1250,440))
    hi=findall(!isnan,truemap[:,:,2]); ci=extrema(getindex.(hi,1)); cj=extrema(getindex.(hi,2)); pad=28
    rI=max(1,ci[1]-pad):min(size(map_m2,1),ci[2]+pad); rJ=max(1,cj[1]-pad):min(size(map_m2,2),cj[2]+pad)
    for (col,(img,ttl)) in enumerate(((truemap[rI,rJ,2],"true f_l (GT regions)"),(recmap[rI,rJ,2],"honest (per-voxel + TV)"),(recmap_gt[rI,rJ,2],"optimistic (GT-boundary pooled)")))
        ax=CM.Axis(f[1,col];title=ttl,aspect=CM.DataAspect(),yreversed=true); CM.hidedecorations!(ax); hm=CM.heatmap!(ax,img;colormap=:jet,colorrange=(0,1)); col==3&&CM.Colorbar(f[1,4],hm;label="f_l")
    end
    CM.Label(f[0,:],"f_l over the heart: honest per-voxel+TV keeps real texture & PVE edges; GT-pooled is flat (uses the boundary we don't have on real fat)";fontsize=12,font=:bold)
    safe_save(joinpath(ASSET,"fig4_honest_vs_pooled.png"),f); f
end

# ╔═╡ aaaa0023-0000-4000-8000-000000000023
# GT vs recovered (jet 0–1) vs signed error (blue–white–red diverging, own colorbar) for ALL THREE materials.
# Circular phantom.
let f=CM.Figure(size=(1320,1050)), Dl=circ
    hi=findall(!isnan,Dl.tru[:,:,2]); ci=extrema(getindex.(hi,1)); cj=extrema(getindex.(hi,2)); pad=25
    rI=max(1,ci[1]-pad):min(size(Dl.tru,1),ci[2]+pad); rJ=max(1,cj[1]-pad):min(size(Dl.tru,2),cj[2]+pad)
    for (row,mat) in enumerate(("f_w","f_l","f_p"))
        tl=Dl.tru[rI,rJ,row]; rf=Dl.rec[rI,rJ,row]
        rl=[isnan(tl[i,j]) ? NaN : rf[i,j] for i in axes(tl,1),j in axes(tl,2)]
        er=[isnan(tl[i,j]) ? NaN : rf[i,j]-tl[i,j] for i in axes(tl,1),j in axes(tl,2)]
        for (col,(img,ttl,cm,cr)) in enumerate(((tl,"true",:jet,(0,1)),(rl,"recovered",:jet,(0,1)),(er,"error",CM.Reverse(:RdBu),(-0.3,0.3))))
            ax=CM.Axis(f[row,col];title=(row==1 ? ttl : ""),ylabel=(col==1 ? mat : ""),aspect=CM.DataAspect(),yreversed=true)
            CM.hidedecorations!(ax;label=false); CM.heatmap!(ax,img;colormap=cm,colorrange=cr)
        end
    end
    CM.Colorbar(f[:,4];colormap=:jet,colorrange=(0,1),label="fraction (true / recovered)")
    CM.Colorbar(f[:,5];colormap=CM.Reverse(:RdBu),colorrange=(-0.3,0.3),label="error (recovered − true)")
    CM.Label(f[0,:],"Circular phantom — true & recovered (jet 0–1) vs error (blue–white–red), f_w / f_l / f_p";fontsize=13,font=:bold)
    safe_save(joinpath(ASSET,"fig8_gt_rec_error_circular.png"),f); f
end

# ╔═╡ aaaa0024-0000-4000-8000-000000000024
# Same triad for the SECTOR validation phantom (held-out shape).
let f=CM.Figure(size=(1320,1050)), Dl=sect
    hi=findall(!isnan,Dl.tru[:,:,2]); ci=extrema(getindex.(hi,1)); cj=extrema(getindex.(hi,2)); pad=25
    rI=max(1,ci[1]-pad):min(size(Dl.tru,1),ci[2]+pad); rJ=max(1,cj[1]-pad):min(size(Dl.tru,2),cj[2]+pad)
    for (row,mat) in enumerate(("f_w","f_l","f_p"))
        tl=Dl.tru[rI,rJ,row]; rf=Dl.rec[rI,rJ,row]
        rl=[isnan(tl[i,j]) ? NaN : rf[i,j] for i in axes(tl,1),j in axes(tl,2)]
        er=[isnan(tl[i,j]) ? NaN : rf[i,j]-tl[i,j] for i in axes(tl,1),j in axes(tl,2)]
        for (col,(img,ttl,cm,cr)) in enumerate(((tl,"true",:jet,(0,1)),(rl,"recovered",:jet,(0,1)),(er,"error",CM.Reverse(:RdBu),(-0.3,0.3))))
            ax=CM.Axis(f[row,col];title=(row==1 ? ttl : ""),ylabel=(col==1 ? mat : ""),aspect=CM.DataAspect(),yreversed=true)
            CM.hidedecorations!(ax;label=false); CM.heatmap!(ax,img;colormap=cm,colorrange=cr)
        end
    end
    CM.Colorbar(f[:,4];colormap=:jet,colorrange=(0,1),label="fraction (true / recovered)")
    CM.Colorbar(f[:,5];colormap=CM.Reverse(:RdBu),colorrange=(-0.3,0.3),label="error (recovered − true)")
    CM.Label(f[0,:],"Sector phantom — true & recovered (jet 0–1) vs error (blue–white–red), f_w / f_l / f_p";fontsize=13,font=:bold)
    safe_save(joinpath(ASSET,"fig9_gt_rec_error_sector.png"),f); f
end

# ╔═╡ aaaa0020-0000-4000-8000-000000000020
# Both held-out composition sets on identical geometry, through the identical estimator. Row 1 =
# physiological (draw_wlp), the deployment headline; row 2 = spanning (diverse_comps), the stress
# test. RMSE is comparable across rows; CCC is NOT — it is a function of the true-value spread, so
# that spread is printed beside every CCC. RMSE leads each annotation for the same reason.
# LAYOUT: the panels must be square (recovered-vs-true ⇒ the identity line has to read at 45°), and a
# free figure size cannot honour that — Makie shrinks an aspect-locked axis inside its cell and leaves
# the slack as whitespace, which is what squeezed these panels to ~220 px and pushed the CCC line past
# the axis frame. So the three panel columns are pinned to the row height with colsize!(Aspect(1,1))
# and the figure is resized to the layout: the squares set the canvas instead of floating in it. The
# annotation is one label per line for the same reason — nothing may depend on the panel being wide.
let f=CM.Figure(size=(1300,860))
    gp = f[2,1] = CM.GridLayout()
    SETS=((nm="physiological\n(draw_wlp) — headline", g=pgeomtag,
           c=((ptfw,ppfw,pmw,psemfw,"f_w"),(ptfl,ppfl,pml,psemfl,"f_l"),(ptfp,ppfp,pmp,psemfp,"f_p"))),
          (nm="spanning\n(diverse_comps) — stress test", g=geomtag,
           c=((tfw,pfw,mw,semfw,"f_w"),(tfl,pfl,ml,semfl,"f_l"),(tfp,pfp,mp,semfp,"f_p"))))
    for (row,S) in enumerate(SETS)
        CM.Label(gp[row,0], S.nm; rotation=pi/2, font=:bold, fontsize=12, tellheight=false)
        for (col,(t,p,mt,sem,nm)) in enumerate(S.c)
            lo=min(minimum(t),minimum(p));hi=max(maximum(t),maximum(p)); d=0.04*(hi-lo)
            ax=CM.Axis(gp[row,col];xlabel="true $nm",ylabel=(col==1 ? "recovered" : ""),title=nm,titlesize=12,
                       aspect=CM.DataAspect(),limits=(lo-d,hi+d,lo-d,hi+d))
            CM.lines!(ax,[lo,hi],[lo,hi];color=:gray,linestyle=:dash)
            CM.errorbars!(ax,t,p,sem;color=(:black,0.55),whiskerwidth=8,linewidth=1.2)   # capped error bars, all 3 materials
            CM.scatter!(ax,t,p;color=[g==:circular ? :steelblue : :orange for g in S.g],markersize=8)
            CM.text!(ax,0.03,0.97;space=:relative,align=(:left,:top),fontsize=10,
                text=@sprintf("RMSE   %.3f\nCCC    %.3f\n  sd(true) %.3f\nslope  %.2f\nR²     %.3f",mt.rmse,mt.ccc,mt.sd_t,mt.slope,mt.r2))
        end
    end
    for col in 1:3; CM.colsize!(gp,col,CM.Aspect(1,1.0)); end
    CM.colgap!(gp,14); CM.rowgap!(gp,10)
    CM.Label(f[1,1],"Recovered vs true — n=$(length(pdrois)) ROIs per set ($(count(==(:circular),pgeomtag)) circular + $(count(==(:sector),pgeomtag)) sector), identical geometry, identical DELIVERED estimator\n(per-voxel decode + σ_f Huber-TV λ=$(TV_LAMBDA), simplex=:$(TV_SIMPLEX), eroded-core pool); the composition distribution differs, plus an independent noise draw · blue=circular, orange=sector\nCompare RMSE between rows, never CCC: CCC ≈ 2·sd_true²/(2·sd_true² + RMSE²) rises with the spread of the truth set, which is printed beside it · error bars = SE of the ROI mean from the RAW decode, n_eff = N/$(round(acf_len,digits=1)) (correlated noise) — NOT std of the TV'd map";fontsize=11,font=:bold,justification=:center,lineheight=1.2)
    CM.rowgap!(f.layout,6); CM.resize_to_layout!(f)
    safe_save(joinpath(ASSET,"fig5_scatter.png"),f); f
end

# ╔═╡ aaaa0021-0000-4000-8000-000000000021
let f=CM.Figure(size=(1250,470)), rr=[r.r for r in integ]
    ax=CM.Axis(f[1,1];xlabel="fat object radius (mm)",ylabel="recovered / true excess lipid",title="Object-extent measure vs integrated-HU")
    CM.scatterlines!(ax,rr,[r.naivelip/r.truelip for r in integ];color=:tomato,markersize=13,label="naive (object extent)")
    CM.scatterlines!(ax,rr,[r.intlip/r.truelip for r in integ];color=:seagreen,markersize=13,label="integrated (+$(Int(FIXED_MARGIN_PX)) px skirt)")
    CM.hlines!(ax,[1.0];color=:gray,linestyle=:dash); CM.axislegend(ax;position=:rb)
    ax2=CM.Axis(f[1,2];xlabel="integration margin (recon-px)",ylabel="recovered / true",title="Conservation vs margin")
    for r in integ; CM.lines!(ax2,r.margins,r.recov./r.truelip;linewidth=2,label=@sprintf("r=%.0f mm",r.r)); end
    CM.hlines!(ax2,[1.0];color=:gray,linestyle=:dash); CM.vlines!(ax2,[FIXED_MARGIN_PX];color=(:black,0.3),linestyle=:dot); CM.axislegend(ax2;position=:rb)
    CM.Label(f[0,:],"Partial volume makes the object-extent measure under-report small fat; integrated-HU recovers it via conservation (bg = local muscle)";fontsize=12,font=:bold)
    safe_save(joinpath(ASSET,"fig6_integrated_hu.png"),f); f
end

# ╔═╡ aaaa0025-0000-4000-8000-000000000025
Markdown.parse("""
## 8 · Conclusion

**Physiological range — the deployment-relevant result.** Compositions drawn from the Woodard-1986 adipose
data (`draw_wlp`), n=$(length(pdrois)) held-out ROIs ($(count(==(:circular),pgeomtag)) circular +
$(count(==(:sector),pgeomtag)) sector):

| fraction | RMSE | CCC | sd(true) | slope |
|---|---|---|---|---|
| **f_water** | **$(round(pmw.rmse,digits=3))** | $(round(pmw.ccc,digits=3)) | $(round(pmw.sd_t,digits=3)) | $(round(pmw.slope,digits=2)) |
| f_lipid | **$(round(pml.rmse,digits=3))** | $(round(pml.ccc,digits=3)) | $(round(pml.sd_t,digits=3)) | $(round(pml.slope,digits=2)) |
| f_protein | **$(round(pmp.rmse,digits=3))** | $(round(pmp.ccc,digits=3)) | $(round(pmp.sd_t,digits=3)) | $(round(pmp.slope,digits=2)) |

**Spanning range — a stress test, not the headline.** Same geometry, same insert count, same estimator; the
composition distribution differs (`diverse_comps`, uniform over the whole W/L/P triangle), plus an independent
noise draw (disjoint sim seeds). At most
$(n_span_phys)/$(length(allrois)) of its ROIs are physiologically plausible: that count is an UPPER BOUND, because
the test is the *marginal* per-fraction 95 % box of `draw_wlp`, a superset of the joint physiological region. Which
is why the physiological set is simulated rather than subset out of this one:

| fraction | RMSE | CCC | sd(true) | slope |
|---|---|---|---|---|
| f_water | $(round(mw.rmse,digits=3)) | $(round(mw.ccc,digits=3)) | $(round(mw.sd_t,digits=3)) | $(round(mw.slope,digits=2)) |
| f_lipid | $(round(ml.rmse,digits=3)) | $(round(ml.ccc,digits=3)) | $(round(ml.sd_t,digits=3)) | $(round(ml.slope,digits=2)) |
| f_protein | $(round(mp.rmse,digits=3)) | $(round(mp.ccc,digits=3)) | $(round(mp.sd_t,digits=3)) | $(round(mp.slope,digits=2)) |

**Compare RMSE across the two tables; do not compare CCC.** For an unbiased, unit-slope estimator
`CCC = 2·sd_true² / (2·sd_true² + RMSE²)` — a function of the truth set's spread as much as of the error. The
spanning set's true f\\_l spread is $(round(ml.sd_t/pml.sd_t,digits=1))× the physiological one
($(round(ml.sd_t,digits=3)) vs $(round(pml.sd_t,digits=3))). Evaluating that identity at the *physiological*
spread with the *spanning* set's own RMSE gives CCC = $(round(ccc_at(pml.sd_t,ml.rmse),digits=3)), which is
where the measured physiological CCC of $(round(pml.ccc,digits=3)) sits — so the gap to
$(round(ml.ccc,digits=3)) is spread, not accuracy. RMSE is range-independent and is what moves when the
estimator moves.

Both sets are scored through the **delivered** estimator — per-voxel decode + σ\\_f-weighted Huber-TV at the
global λ=$(TV_LAMBDA), simplex=`:$(TV_SIMPLEX)`, the same chain `wlp_apply` ships, so these tables and the
delivered map (fig 3/7) cannot disagree. Detectability on the physiological set:
**$(round(Int,100mean(pdHU_hi.<5)))% of ROIs < 5 HU at $(Int(EHI)) keV** (mean $(round(mean(pdHU_hi),digits=1)) HU).

**keV pair — $(Int(ELO))/$(Int(EHI)).** This pair is intentionally ill-conditioned (150 keV is a clinically
standard VMI, but the two energies sit above the photoelectric-rich low-keV regime): the W/L/P triangle is a
near-collinear sliver, **cond(G) = $(round(cond([PL[1]-PW[1] PP[1]-PW[1]; PL[2]-PW[2] PP[2]-PW[2]]),digits=1))**
(≈3.5× a low-keV pair). Yet the held-out **ROI-level error stays small on both sets** (f\\_l RMSE
$(round(pml.rmse,digits=3)) physiological / $(round(ml.rmse,digits=3)) spanning) — the √N eroded-core pooling
absorbs the per-voxel conditioning penalty, and the inter-energy noise correlation ρ=$(round(ρ,digits=2)) is low enough to
help the separation. The penalty surfaces only in the per-voxel maps and the integrated-HU total; conditioning
number alone overpredicts it. The pair is a single `WLP_PAIR` knob.

**Point accuracy** is read off RMSE on the eroded interior cores: worst-fraction RMSE
$(round(maximum((pmw.rmse,pml.rmse,pmp.rmse)),digits=3)) physiological, $(round(maximum((mw.rmse,ml.rmse,mp.rmse)),digits=3)) spanning. As expected on a uniform
phantom, per-voxel vs pool-then-decode barely differ there (spanning f\\_l RMSE $(round(ml.rmse,digits=3)) vs $(round(ml_pool.rmse,digits=3))). The honesty cost of the ground-truth
boundary shows up in the **delivered map** (fig 3–4): the boundary-agnostic per-voxel+TV map keeps real texture
and PVE edges, whereas the GT-pooled map is flat because it uses a boundary real fat doesn't provide.

**The denoiser is fitted, not admired.** λ=$(TV_LAMBDA) is not a setting: it is the golden-section minimiser of
per-voxel RMSE vs GT over the **calibration** thoraxes ($(_gold.n) evaluations on log₁₀λ ∈ [0.1,100]; §6.5). The
held-out circular and sector scans are absent from that objective, so the table above is a test score, not a
training score — and λ carries no literal, so a new scanner, dose or keV pair refits it.

**Does λ depend on the material? Weakly — and far less than λ\\* depends on the region.** The question is worth
asking because σ\\_f, the noise the TV weight balances against, is a function of composition. It is answered in
§6.5 / figs 11–12, and the answer is mostly negative, for four measured reasons.

*(i) The objective is nearly flat in λ.* Beyond λ ≈ 30 the calibration per-voxel RMSE changes by only a few
percent out to λ = $(round(Int,LAMS_FIT[end])) (fig 12A). An argmin taken on a flat curve is dominated by noise,
so "this insert's own λ\\*" is a weakly determined quantity before any model is fitted to it.

*(ii) On the sector geometry λ\\* does not exist at all.* Its curve never turns back up:
$(_pin_s)/$(count(_iss)) sector wedges pin at the top of the grid, because a large, low-perimeter region absorbs
unlimited smoothing before the boundary reaches its eroded core. A quantity with an interior optimum on discs and
none on wedges is a property of the **region**, not of the material inside it.

*(iii) With the censored optima excluded, the composition effect is marginal.* $(_nsat)/$(length(lam_y))
calibration inserts also pin, and they sit at low f\\_l — including them anchors the left end of the regression
and manufactures a steep slope. Dropped, the fit gives f\\_l t = $(round(_tstat[2],digits=1)), f\\_p t =
$(round(_tstat[3],digits=1)), **R² = $(round(r2_lam,digits=2))** on n = $(length(_ylam)).

*(iv) Neither candidate mechanism survives.* σ\\_f — the one channel that is a pure per-voxel composition
quantity, hence geometry-free by construction — varies only
$(round(100*(maximum(_sfl_diag)/minimum(_sfl_diag)-1),digits=1))% across the whole composition range, explains
R² = $(round(_r2_sig,digits=2)) alone and t = $(round(_t_sig,digits=2)) beside the fractions. The bias-channel
alternative, contrast to the surrounding ring, explains R² = $(round(Md.r2,digits=2)) alone; with f\\_l it reaches
R² = $(round(Mfd.r2,digits=2)) and neither term survives (t = $(round(Mfd.t[2],digits=1)) / $(round(Mfd.t[4],digits=1))),
because in this phantom the background is fixed muscle and the two are collinear (r = $(round(cor(G_fl[_isc],G_dhu[_isc]),digits=2))).

**What CAN be said geometry-free.** Comparing the two shapes with geometry as a nuisance intercept (fig 12B), the
composition *slopes* are not distinguishable (interaction t = $(_testable ? string(round(Mgi.t[5],digits=2)) : "n/a")),
while the intercepts clearly are: the sector sits about $(round(10^(_slope_s === nothing ? 0.0 : _slope_s.c[1]-_slope_c.c[1]),digits=1))× higher in λ\\*.
So the shape of the story is "geometry sets the level, composition adds a weak tilt" — but the tilt is too weak
and too flat to be worth parameterizing, which is exactly what the delivered numbers show: λ(f̂) runs
×$(round(_model_cost,digits=3)) on calibration and ×$(round(_sect_ratio,digits=2)) on the held-out sector, i.e.
barely distinguishable from a single global λ in either direction.

The global λ therefore ships; λ(f̂) is carried, reported, and off by default (`lambda=:model` to enable, or
`lambda_model.default` in the model card for the offline consumers). Making a λ(f̂) surface real would need λ\\*
measured across **geometries** as well as compositions — and it would still inherit a methodological gap this
notebook did not close: λ\\* is measured from *global*-λ sweeps but deployed **per voxel**, which assumes a
separability that a spatially varying λ does not have.

**What it costs, plainly.** The objective is the *map*, and the map is not free at the region level: vs the raw
decode, the shipped λ multiplies the spanning-set ROI f\\_l RMSE by **$(round(_rratio,digits=2))×**, and the
physiological-set ROI f\\_l RMSE by **$(round(rs_p_ship.m[2].rmse/rs_p_raw.m[2].rmse,digits=2))×**, while CCC
moves only $(round(_dccc,digits=4)). That is the honest price of a per-voxel objective, and it is quoted rather than
buried in CCC's third decimal — CCC is dominated by the between-ROI spread and is nearly blind to this. Anyone
who needs region means more than maps should state an ROI-aware objective **and fit it on calibration**; what is
not allowed is tuning λ against the held-out table.

Three traps are worth naming. Smoothness is not accuracy: within-core σ falls monotonically with λ while RMSE
turns back up, so an eye-tuned λ over-smooths and pays in bias. The simplex projection must fire **once**, not
per sweep — rectifying every sweep is the same per-voxel Jensen bias this notebook refuses for the pooled decode
(and on calibration `:once` also happens to beat both `:each` and `:never` on per-voxel RMSE). And while the
λ(f̂) *form* transfers (it is evaluated at the observable decode, no GT at deployment), its **coefficients are
supervised by phantom GT** — that limit is measured, not assumed: a GT-free MC-SURE (correlated probe, §6.5)
picks λ=$(LAM_SURE) instead of $(LAM_GT) and costs ×$(round(_sure_cost,digits=2)) per-voxel RMSE, so it is
carried as a reference and not shipped. Refit the coefficients per scanner/dose on a phantom (the TOML's
`insert_*` table is the recipe) rather than copying the numbers.

**Integrated-HU** (fig 6) is the answer to partial-volume underestimation of small fat: the object-extent
measure loses $(round(Int,100-100*minimum(r.naivelip/r.truelip for r in integ)))% of a 4 mm fat object, while
integrating an affine decode over the object+skirt with a local muscle background recovers it to
$(round(Int,100*minimum(r.intlip/r.truelip for r in integ)))–$(round(Int,100*maximum(r.intlip/r.truelip for r in integ)))% via mass conservation. The affine decode carries a separate
$(round(Int,100*(FAT_AFF/IFL-1)))% composition bias at f_l=$(IFL) (linearization error), common to both estimators. Real-data caveats:
integrated-HU fixes the *numerator* (total lipid) — a region *mean* still needs a segmentation denominator; the
local background must be a field (not a constant) because PVAT muscle isn't uniform; and conservation is exact
only for linear/FBP recon, so a clinical DLIR/QIR transfer must re-earn it empirically.
""")

# ╔═╡ Cell order:
# ╟─aaaa0002-0000-4000-8000-000000000002
# ╟─aaaa0003-0000-4000-8000-000000000003
# ╠═aaaa0001-0000-4000-8000-000000000001
# ╠═aaaa0004-0000-4000-8000-000000000004
# ╟─aaaa0005-0000-4000-8000-000000000005
# ╠═aaaa0006-0000-4000-8000-000000000006
# ╟─aaaa0007-0000-4000-8000-000000000007
# ╟─aaaa0008-0000-4000-8000-000000000008
# ╟─aaaa0029-0000-4000-8000-000000000029
# ╟─aaaa0035-0000-4000-8000-000000000035
# ╟─aaaa0009-0000-4000-8000-000000000009
# ╟─aaaa0010-0000-4000-8000-000000000010
# ╟─aaaa0030-0000-4000-8000-000000000030
# ╟─aaaa0011-0000-4000-8000-000000000011
# ╠═aaaa0012-0000-4000-8000-000000000012
# ╟─aaaa0013-0000-4000-8000-000000000013
# ╠═aaaa0014-0000-4000-8000-000000000014
# ╟─aaaa0031-0000-4000-8000-000000000031
# ╠═aaaa0032-0000-4000-8000-000000000032
# ╟─aaaa0033-0000-4000-8000-000000000033
# ╟─aaaa0034-0000-4000-8000-000000000034
# ╠═aaaa0026-0000-4000-8000-000000000026
# ╠═aaaa0027-0000-4000-8000-000000000027
# ╠═aaaa0028-0000-4000-8000-000000000028
# ╟─aaaa0015-0000-4000-8000-000000000015
# ╟─aaaa0016-0000-4000-8000-000000000016
# ╟─aaaa0017-0000-4000-8000-000000000017
# ╟─aaaa0018-0000-4000-8000-000000000018
# ╟─aaaa0022-0000-4000-8000-000000000022
# ╟─aaaa0019-0000-4000-8000-000000000019
# ╟─aaaa0023-0000-4000-8000-000000000023
# ╟─aaaa0024-0000-4000-8000-000000000024
# ╟─aaaa0020-0000-4000-8000-000000000020
# ╟─aaaa0021-0000-4000-8000-000000000021
# ╟─aaaa0025-0000-4000-8000-000000000025
