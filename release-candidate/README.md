# PC-PSSC: reproducible numerical experiments

Release candidate; the repository remains private. Public release requires the
author's explicit approval and the checks in `PUBLICATION_CHECKLIST.md`.

This package compares **PD** (the baseline primal-dual algorithm) with
**PD-Reset**. Historical code identifiers and result columns remain `cui` and
`reset`; this mapping avoids changing saved measurements.

## Layout

- `experiments/src/pcpssc/`: algorithms, instance model, generators and MILP.
- `experiments/scripts/`: batch execution, audits, analysis and plotting.
- `experiments/tests/`: correctness tests.
- `data/instances/`: 360 frozen instances and a relative-path manifest.
- `data/raw_results/`: unchanged formal algorithm, exact-solver and tie-test records.
- `data/processed/`: saved final tables and statistics (not intermediate drafts).
- `data/figures/`: regenerated figures labelled PD and PD-Reset, in PDF/PNG/SVG.
- `verification/`: fresh feasibility/objective audit and file checksums.
- `PROVENANCE.json`: original/candidate checksums and documented transformations.

The private backup, manuscript, reference PDFs, original benchmark files, caches,
temporary files and machine-specific manifests are not part of this package.

## Quick start

Use Python 3.12.14. Extract the candidate archive and open a terminal in its root.
Create an environment on a disk with sufficient free space, then run:

```text
python -m pip install -r requirements-reproduction.txt
python reproduce.py --output regenerated/run1
```

The second command audits the saved data, rebuilds the final tables and paired
statistics, and generates all three figures. It does not rerun MILP or replace
historical timings. An existing output directory is rejected. Reproduction uses
relative paths and works independently of the author's original disk layout.
The analysis uses 10,000 paired bootstrap samples and two-sided Wilcoxon
signed-rank tests with Holm correction; see the analysis script for exact settings.

For lightweight checks:

```text
python -m pytest experiments/tests
python reproduce.py --output regenerated/audit1 --audit-only
```

`pytest` is needed only for the test command. Core reproduction dependencies are
pinned in `requirements-reproduction.txt`; install pytest separately to run tests.

## New runs

To obtain new algorithm timings, use `run_approximation_batch.py` with the saved
manifest and a new result filename. Set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`
and `MKL_NUM_THREADS` to `1` before launching Python. Do not run other computational
jobs concurrently with formal timing. Historical timings used one warm-up and
five timed runs per instance; the median is reported. Parsing and serialization
are excluded. New timings depend on hardware and are not replacements for the
published measurements.

Instances have n = 30, 60, 90, 120, 150, 180, with 40 synthetic and 20
OR-Library-derived instances at each size. There are 720 algorithm records and
360 MILP records; 313 instances were solved to optimality, and 47 were not solved
to optimality within the time limit. Only solved-to-optimality instances enter
the strict ALG/OPT statistics; all instances enter the paired relative comparison.

Historical runs used 64-bit Windows 11 and Python 3.12.14. Each raw record stores
the available hardware, package, thread and solver information. Exact runs used
SciPy/HiGHS in earlier batches and highspy 1.15.1 with a feasible MIP start for
n = 180. Time-limited reruns can return different incumbents or bounds.

## Data origins, attribution and license

See `THIRD_PARTY_DATA.md` for benchmark origins and the pending redistribution
review. Seeds, configurations and source benchmark checksums are retained in the
instance metadata. Instance generation is implemented in `design.py`,
`generator.py`, `orlib.py` and `build_instances.py`.

Paper citation and licensing will be finalized before public release. No open
source or data license has yet been selected, and this private candidate grants
no additional redistribution rights. See `PUBLICATION_CHECKLIST.md`.
