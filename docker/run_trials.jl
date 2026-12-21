# Runs one of the authors' Rover trial scripts without its hard-coded final call
# (which plots to /Users/... and /home/... paths) and calls the trial function with
# the requested budget and number of trials, plots disabled.
#
# usage: julia run_trials.jl <bmdp|pomdp> <budget> <num_trials> [first_trial]
# Trial i uses MersenneTwister(1234 + i) (the authors' seeding), so trials first_trial ..
# first_trial + num_trials - 1 are the same maps whichever process runs them.
which = ARGS[1]
budget = parse(Float64, ARGS[2])
n_trials = parse(Int, ARGS[3])
first_trial = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 1
root = get(ENV, "SBO_ROOT", "/workspace/SBO_AIPPMS")

if which == "bmdp"
    script = joinpath(root, "Rover", "GP_BMDP_Rover", "Trials_RoverBMDP.jl")
    call = "solver_test_RoverBMDP"
elseif which == "pomdp"
    script = joinpath(root, "Rover", "POMDP_Rover", "Trials_RoverPOMDP.jl")
    call = "solver_test_RoverPOMDP"
else
    error("first argument must be bmdp or pomdp")
end

# drop the top-level call at the end of the upstream script (include with a mapexpr, so the
# script's relative include()s still resolve from its own folder)
skip_call(ex) = (ex isa Expr && ex.head == :call && ex.args[1] == Symbol(call)) ? nothing : ex
include(skip_call, script)

f = getfield(Main, Symbol(call))
println("[demo] running $(call) budget=$(budget) trials=$(first_trial)..$(first_trial + n_trials - 1) sigma_spec=0.1")
if which == "bmdp"
    Base.invokelatest(f, "demo"; number_of_sample_types=10, seed=1234 + first_trial - 1, total_budget=budget,
                      num_graph_trials=n_trials, use_ssh_dir=false, plot_results=false, run_raster=true)
else
    Base.invokelatest(f, "demo"; number_of_sample_types=10, seed=1234 + first_trial - 1, total_budget=budget,
                      num_graph_trials=n_trials, use_ssh_dir=false, plot_results=false)
end
