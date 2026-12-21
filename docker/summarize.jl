# Parses the per-trial rewards printed by the authors' trial scripts
# ("gp_mcts_reward = x", "raster_reward = x", "pomcp_gcb_reward = x", "pomcp_basic_reward = x")
# and compares the means with Table II of the paper (sigma_s = 0.1).
#
# usage: julia summarize.jl <budget> <log files...>
using Statistics

budget = parse(Int, ARGS[1])
paper = Dict(  # Table II, sigma_s = 0.1: POMCP, POMCP-GCB, MCTS-DPW, Raster
    30  => Dict("POMCP" => 0.80, "POMCP-GCB" => 0.96, "MCTS-DPW" => 3.42, "Raster" => NaN),
    60  => Dict("POMCP" => -0.04, "POMCP-GCB" => 1.36, "MCTS-DPW" => 4.84, "Raster" => NaN),
    100 => Dict("POMCP" => -0.50, "POMCP-GCB" => 1.12, "MCTS-DPW" => 5.60, "Raster" => 2.24),
)[budget]
keys_ = ["pomcp_basic_reward" => "POMCP", "pomcp_gcb_reward" => "POMCP-GCB",
         "gp_mcts_reward" => "MCTS-DPW", "raster_reward" => "Raster"]
vals = Dict(name => Float64[] for (_, name) in keys_)
for file in ARGS[2:end], line in eachline(file)
    for (k, name) in keys_
        m = match(Regex("^" * k * " = (\\S+)"), line)
        m === nothing || push!(vals[name], parse(Float64, m.captures[1]))
    end
end

means = Dict{String,Float64}()
println("[demo] Rover Exploration, sigma_s = 0.1, budget = $(budget)")
println("[demo] method      n    mean    std     paper(Table II)")
for (_, name) in keys_
    v = vals[name]
    isempty(v) && continue
    means[name] = mean(v)
    sd = length(v) > 1 ? std(v) : NaN
    println("[demo] ", rpad(name, 10), lpad(length(v), 4), lpad(round(means[name], digits=2), 8),
            lpad(round(sd, digits=2), 7), lpad(paper[name], 10))
end

# Pass criterion (fixed before the first run): MCTS-DPW mean within 1.0 of the paper,
# MCTS-DPW the best of the methods run, and (budget 100) raster within 0.5 of the paper.
checks = Pair{String,Bool}[]
d = means["MCTS-DPW"]
push!(checks, "MCTS-DPW |mean - $(paper["MCTS-DPW"])| <= 1.0" => abs(d - paper["MCTS-DPW"]) <= 1.0)
push!(checks, "MCTS-DPW best of methods run" => all(d > v for (n, v) in means if n != "MCTS-DPW"))
if haskey(means, "Raster") && !isnan(paper["Raster"])
    push!(checks, "Raster |mean - $(paper["Raster"])| <= 0.5" => abs(means["Raster"] - paper["Raster"]) <= 0.5)
end
for (c, ok) in checks
    println("[demo] check: ", c, " -> ", ok ? "ok" : "FAIL")
end
println("[demo] RESULT: ", all(last.(checks)) ? "PASS" : "FAIL",
        " (", join(["$(n)=$(round(v, digits=2))" for (n, v) in sort(collect(means))], ", "), ")")
