# Reproduction

Use the existing synchronized Python 3.11 workspace and local development assets. From repository root, activate .venv in PowerShell. The study assumes the original six-unit .cache/v41 feature files and local WAV paths. Do not substitute a reserved set. The historical curves use .cache/v43/plots.npz produced by the V4.3 comparison run described in [the prior log](../v43/experiment-log.md). Preserve the historical files if recreating them in another checkout.

    $env:OPENBLAS_NUM_THREADS = "1"
    $env:MPLCONFIGDIR = "$PWD/.cache/v44"
    python -m experiments.v44.features
    python -m experiments.v44.study
    python -m experiments.v44.banks
    python -m experiments.v44.events
    python -m experiments.v44.probes
    python -m experiments.v44.report
    node --check frontend/v4/app.js
    uv run python scripts/tasks.py check

Run sequentially and wait for every process. The study writes intermediate results after each configuration. Confirm 13 fit groups and 20 comparison methods before interpreting the report. Re-extract features whenever inputs or code change. Repeating the procedure replaces generated research results, including host-dependent timings. No training checkpoint is required.

For an optional local model probe use python -m tools.local_ai. The default adapter only talks to localhost. No inference is required for the numerical results. See [queue](qwen-contributions.md).

The target VM is loud. Record on the client close to the machine. Background noise can invalidate comparisons. HTTPS and host capability need independent validation.
