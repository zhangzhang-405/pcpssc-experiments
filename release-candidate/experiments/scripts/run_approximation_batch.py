from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import platform
import random
import statistics
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pcpssc.algorithms import run_cui_consistent, run_reset
from pcpssc.model import Instance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, action="append")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"raw output is append-only; choose a new path: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line]
    if args.n:
        allowed_n = set(args.n)
        rows = [row for row in rows if int(row["n"]) in allowed_n]

    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
    }
    algorithms = {"cui": run_cui_consistent, "reset": run_reset}
    completed = 0
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        for manifest_row in rows:
            instance = Instance.load(Path(manifest_row["path"]))
            for function in algorithms.values():
                for _ in range(args.warmups):
                    warmup = function(instance, args.tolerance)
                    if not warmup.feasible:
                        raise RuntimeError(f"infeasible warm-up result: {instance.instance_id}")

            timing_rng = random.Random(int(manifest_row["sha256"][:16], 16))
            results_by_algorithm = {name: [] for name in algorithms}
            execution_order = []
            for repetition in range(args.repetitions):
                order = list(algorithms)
                timing_rng.shuffle(order)
                execution_order.append(order)
                for name in order:
                    result = algorithms[name](instance, args.tolerance)
                    if not result.feasible:
                        raise RuntimeError(f"infeasible {name} result: {instance.instance_id}")
                    results_by_algorithm[name].append(result)

            for name, results in results_by_algorithm.items():
                reference = results[0]
                if any(result.selected_sets != reference.selected_sets for result in results[1:]):
                    raise RuntimeError(f"nondeterministic {name} output: {instance.instance_id}")
                record = {
                    "record_type": "approximation",
                    "run_started_utc": datetime.now(timezone.utc).isoformat(),
                    "design_id": manifest_row["design_id"],
                    "instance_id": instance.instance_id,
                    "instance_sha256": manifest_row["sha256"],
                    "source": instance.source,
                    "n": instance.n,
                    "m": instance.m,
                    "r": instance.r,
                    "k": instance.k,
                    "algorithm": name,
                    "warmups": args.warmups,
                    "repetitions": args.repetitions,
                    "runtime_seconds_all": [result.runtime_seconds for result in results],
                    "runtime_seconds_median": statistics.median(
                        result.runtime_seconds for result in results
                    ),
                    "execution_order": execution_order,
                    "result": asdict(reference),
                    "environment": environment,
                }
                stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                stream.flush()
            completed += 1
            print(f"[{completed}/{len(rows)}] {instance.instance_id}")
    print(json.dumps({"instances": completed, "records": completed * 2, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()

