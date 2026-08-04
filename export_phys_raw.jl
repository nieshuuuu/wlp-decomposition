# Export the PHYSIOLOGICAL (draw_wlp) test set as .raw, mirroring the notebook's data/recon export.
# The notebook keeps this set in its .jls cache only (to keep data/recon small), so it has no portable
# form — this produces one for sending out. Geometry and label stacks are IDENTICAL to the spanning
# set, so the label masks are copied from data/recon/test/ rather than regenerated.
# Byte layout must match the notebook exactly: column-major Float32/UInt8, little-endian, not
# dim2-reversed. stdlib only — no notebook, no BasisSimulator.

using Serialization, Printf

const ROD0 = 8                       # first insert label, matches wlp_decomposition.jl:292
const ELO, EHI = 70, 150

root  = @__DIR__
cache = joinpath(root, "data", "wlp_phys_cache_70_150.jls")
src   = joinpath(root, "data", "recon", "test")          # shared label stacks live here
out   = joinpath(root, "data", "recon", "physiological")

d = deserialize(cache)
mkpath(out)

dims3(M) = "$(size(M,1))x$(size(M,2))x$(size(M,3))"
wf32(base, kev, M) = write(joinpath(out, "$(base)_vmi$(kev)keV_$(dims3(M))_float32.raw"), Array{Float32}(M))
scan(base, s) = (wf32(base, ELO, s.hu_lo); wf32(base, EHI, s.hu_hi))

rows = Tuple{String,Any}[]
for (i, s) in enumerate(d.pcircsims); scan("phys_circular_sim$i", s); push!(rows, ("phys_circular_sim$i", s.comps)); end
for (i, s) in enumerate(d.psectsims); scan("phys_sector_sim$i",  s); push!(rows, ("phys_sector_sim$i",  s.comps)); end

open(joinpath(out, "label_comps.csv"), "w") do io
    println(io, "scan,label,f_water,f_lipid,f_protein")
    for (name, comps) in rows, (k, c) in enumerate(comps)
        @printf(io, "%s,%d,%.4f,%.4f,%.4f\n", name, ROD0 - 1 + k, c[1], c[2], c[3])
    end
end
for f in ("labels_circular_512x512x3_uint8.raw", "labels_sector_512x512x3_uint8.raw")
    cp(joinpath(src, f), joinpath(out, f); force=true)
end

# round-trip: bytes on disk must reread to the exact array, and the CSV truth must match the ROI truth
p = joinpath(out, "phys_circular_sim1_vmi$(ELO)keV_512x512x3_float32.raw")
@assert reshape(reinterpret(Float32, read(p)), 512, 512, 3) == Array{Float32}(d.pcircsims[1].hu_lo) "raw round-trip mismatch — byte layout wrong"
let r = d.pcircrois[1], c = d.pcircsims[1].comps[r.lab - ROD0 + 1]
    @assert all(isapprox.((r.fw, r.fl, r.fp), c; atol=1e-9)) "label→composition indexing is off by the ROD0 offset"
end
@assert length(rows) == 9 && sum(length(c) for (_, c) in rows) == 129 "expected 9 scans / 129 ROIs, got $(length(rows)) / $(sum(length(c) for (_,c) in rows))"

println("wrote $(length(rows)) scans (", sum(length(c) for (_, c) in rows), " ROIs) → ", out)
