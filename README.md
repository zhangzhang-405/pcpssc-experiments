# PC-PSSC experiments (private archive)

Confidential research backup. Do not change repository visibility without the author's explicit approval.

Download `archives/pcpssc-private-20261012.zip` and extract it to access the code, 360 instances, raw results, processed results, figures, reproducibility instructions and integrity records.

The full archive documentation follows.

# PC-PSSC experiments: private research archive

This archive is confidential and intended for a **private GitHub repository**.
Do not make it public until the author explicitly approves publication.
No publication schedule or automatic visibility change is configured.

## Contents

- `experiments/`: implementation, generation, execution, analysis and plotting scripts.
- `data/instances/`: frozen instances, original manifests and a portable manifest.
- `data/raw_results/`: unchanged approximation, MILP and tie-sensitivity outputs.
- `data/processed/`: final and interim tables, statistics and original audits.
- `data/figures/`: all existing PDF, SVG and PNG figures.
- `data/public_benchmarks/`: locally archived OR-Library inputs.
- `verification/`: fresh audit using the copied portable instances.
- `COPY_INTEGRITY.json` and `SHA256SUMS.txt`: copy and archive integrity records.

The manuscript and reference papers, virtual environment, caches and temporary
renders are excluded. Empty log directories have no files to archive.
Original files, including their historical paths and metadata, are preserved
byte-for-byte. A public release must review these metadata and third-party data
redistribution permissions. No license is granted by this private backup.

## Experimental conventions

The manuscript names the methods **PD** and **PD-Reset**. Historical raw records
and implementation identifiers remain `cui` and `reset` for traceability.
There are 360 formal instances (240 synthetic and 120 OR-Library-derived),
720 approximation records and 360 exact-solver records. Of the exact solves,
313 reached optimality and 47 reached the time limit without proving optimality.
Formal algorithm timings use one thread, one warm-up and five repetitions;
the per-instance median is the reported time. Independent MILP solves may run
in separate processes with one thread per worker. See `experiments/PROTOCOL.md`.
Historical protocol restrictions on external transmission predate the author's
authorization for this private backup and still apply to public disclosure.

## Reproduce analyses

Use Python 3.12.14 and install `requirements-reproduction.txt` in a fresh
environment. Run commands from the extracted archive root. The original
manifest contains historical absolute paths; use `manifest_portable.jsonl`.

In PowerShell:

```powershell
$exactArgs = @()
Get-ChildItem data/raw_results/exact_*.jsonl | Sort-Object Name | ForEach-Object {
    $exactArgs += '--exact'
    $exactArgs += $_.FullName
}
python experiments/scripts/audit_results.py data/instances/manifest_portable.jsonl data/raw_results/approximations_primary_20260911.jsonl @exactArgs --audit-output regenerated/audit.json --checksums-output regenerated/checksums.txt
python experiments/scripts/summarize_final_results.py data/instances/manifest_portable.jsonl data/raw_results/approximations_primary_20260911.jsonl @exactArgs --output-prefix regenerated/final
python experiments/scripts/analyze_quality_runtime.py regenerated/final_instances.csv --output-prefix regenerated/analysis
python experiments/scripts/make_paper_figures.py regenerated/final_instances.csv regenerated/figures
python experiments/scripts/make_paper_figures.py regenerated/final_instances.csv regenerated/figures --svg-only
```

Scripts refuse to overwrite result files; use a new output directory when
repeating these commands. Plot labels retain their historical Cui/Reset names;
the mapping above defines the manuscript names.

## Re-run algorithms

These runs generate new timings and do not replace historical measurements.
Set thread limits before starting Python, and avoid concurrent computational
jobs while measuring formal algorithm timings:

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python experiments/scripts/run_approximation_batch.py data/instances/manifest_portable.jsonl regenerated/approximations.jsonl
```

Exact solving is unnecessary to reproduce the saved analyses. To regenerate
instances from the archived public inputs, copy `data/public_benchmarks/` into
an empty data root under the same directory name, then run:

```powershell
python experiments/scripts/build_instances.py --data-root PATH_TO_NEW_DATA_ROOT
```

Solver interfaces changed during the historical experiment (SciPy/HiGHS for
earlier batches and highspy 1.15.1 with a feasible MIP start for n=180). Per-record
metadata are authoritative. Re-running the current solver code may produce
different incumbents, times or optimality outcomes on time-limited instances.
