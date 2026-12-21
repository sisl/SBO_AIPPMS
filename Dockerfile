# Replication image for "Sequential Bayesian Optimization for Adaptive Informative Path
# Planning with Multimodal Sensing" (Ott, Balaban, Kochenderfer, ICRA 2023).
#
# Build:  docker build -t osrr/sisl__sbo_aippms:demo .
# Run:    docker run --rm --cpus=3 osrr/sisl__sbo_aippms:demo
#         (Rover Exploration, sigma_s = 0.1, budget 100, 15 maps in 3 processes: MCTS-DPW, raster,
#          POMCP, POMCP-GCB; prints "[demo] RESULT: PASS|FAIL" against Table II)
# Options: -e BUDGET=30|60|100  -e TRIALS=50 (paper)  -e JOBS=3  -e FIRST=16  -e METHODS="bmdp"  -e OUT_DIR=/out
#
# CPU only. The repository has no Project.toml; docker/setup_env.jl pins the paper's era
# (Julia 1.8, POMDPs.jl 0.9).
FROM julia:1.8.5-bullseye

ENV JULIA_DEPOT_PATH=/opt/julia-depot \
    SBO_ENV=/opt/sbo-env \
    SBO_ROOT=/workspace/SBO_AIPPMS \
    JULIA_NUM_PRECOMPILE_TASKS=3 \
    JULIA_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    GKSwstype=100

RUN useradd -m -u 1000 runner \
    && mkdir -p "$JULIA_DEPOT_PATH" "$SBO_ENV" \
    && chown runner:runner "$JULIA_DEPOT_PATH" "$SBO_ENV"

COPY --chown=runner:runner docker/setup_env.jl /workspace/SBO_AIPPMS/docker/setup_env.jl
USER runner
RUN julia /workspace/SBO_AIPPMS/docker/setup_env.jl

COPY --chown=runner:runner . /workspace/SBO_AIPPMS
WORKDIR /workspace/SBO_AIPPMS
CMD ["/workspace/SBO_AIPPMS/docker/run_demo.sh"]
