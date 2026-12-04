# PC-PSSC numerical experiments

This repository provides the code, instances, and saved results for the numerical comparison of the baseline primal-dual algorithm (**PD**) and its variant with dual-variable resets (**PD-Reset**).

## Reproduce the tables and figures

Download the [experiment package (ZIP)](release-candidate/pcpssc-release-candidate-20261012-v3.zip), check its [SHA-256 checksum](release-candidate/ARCHIVE_SHA256.txt), and extract it. The package includes 360 instances (240 synthetic and 120 derived from OR-Library benchmarks), saved algorithm and MILP results, and reference tables and figures.

With Python 3.12.14, open a terminal in the extracted directory containing `reproduce.py`. In a fresh Python environment, run:

```sh
python -m pip install -r requirements-reproduction.txt
python reproduce.py --output regenerated/run1
```

The script audits the saved results and uses them to regenerate the tables and figures. Use a new output directory for each run. The output includes per-instance results in `final_instances.csv`, grouped results in `final_summary.csv`, quality and runtime statistics in `analysis_*.csv`, and the three figures in `figures/`.

The saved results cover 313 instances for which optimality was proved and 47 for which the solver reached its time limit without proving optimality. The strict ALG/OPT statistics use the 313 proved-optimal instances. The paired comparison of PD and PD-Reset uses all 360 instances. The identifiers `cui` and `reset` in the saved records correspond to PD and PD-Reset, respectively.

See the [experiment documentation](release-candidate/README.md) for the file layout and instructions for new timing runs, the [validation report](release-candidate/VALIDATION.md) for the checks performed when packaging the experiments, and [benchmark provenance](release-candidate/THIRD_PARTY_DATA.md) for the OR-Library sources and the status of redistribution permissions.
