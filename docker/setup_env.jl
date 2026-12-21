# Creates the Julia environment for the Rover experiments (GP_BMDP_Rover and POMDP_Rover).
# The repository ships no Project.toml/Manifest.toml; versions are constrained to the
# paper's era (Julia 1.8, POMDPs.jl 0.9, autumn 2022) and resolved by Pkg.
using Pkg
Pkg.activate(ENV["SBO_ENV"])
Pkg.add([
    PackageSpec(name="POMDPs", version="0.9"),
    PackageSpec(name="POMDPModelTools", version="0.3"),
    PackageSpec(name="POMDPPolicies", version="0.4"),
    PackageSpec(name="POMDPModels", version="0.4"),
    PackageSpec(name="BasicPOMCP", version="0.3"),
    PackageSpec(name="MCTS", version="0.5"),
    PackageSpec(name="KernelFunctions", version="0.10"),
    PackageSpec(name="Plots", version="1"),
    PackageSpec(name="Images", version="0.25"),
    PackageSpec(name="Colors"),
    PackageSpec(name="Distributions"),
    PackageSpec(name="StatsBase"),
    PackageSpec(name="StaticArrays"),
    PackageSpec(name="Parameters"),
])
Pkg.precompile()
Pkg.status()
