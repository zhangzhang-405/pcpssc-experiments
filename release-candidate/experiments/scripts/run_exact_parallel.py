from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any

import numpy as np
import scipy
import highspy


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pcpssc.exact import solve_exact
from pcpssc.model import Instance


TIME_LIMITS = {30: 300, 60: 300, 90: 600, 120: 900, 150: 1200, 180: 1800}


def _solve_one(task: dict[str, Any]) -> dict[str, Any]:
    # These are set again inside each spawned worker before NumPy/HiGHS work.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    manifest_row = task["manifest_row"]
    instance = Instance.load(Path(manifest_row["path"]))
    time_limit = float(task["time_limit"])
    result = solve_exact(instance, time_limit)
    return {
        "record_type": "exact",
        "run_started_utc": datetime.now(timezone.utc).isoformat(),
        "design_id": manifest_row["design_id"],
        "instance_id": instance.instance_id,
        "instance_sha256": manifest_row["sha256"],
        "source": instance.source,
        "n": instance.n,
        "m": instance.m,
        "r": instance.r,
        "k": instance.k,
        "time_limit_seconds": time_limit,
        "result": asdict(result),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, action="append", required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--override-time-limit", type=float)
    parser.add_argument(
        "--exclude-results",
        type=Path,
        action="append",
        default=[],
        help="skip design_ids already present in an existing JSONL result file",
    )
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    if args.output.exists():
        raise FileExistsError(f"raw output is append-only; choose a new path: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    excluded_design_ids: set[str] = set()
    for result_path in args.exclude_results:
        for line_number, line in enumerate(
            result_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line:
                continue
            record = json.loads(line)
            if record.get("record_type") != "exact" or "design_id" not in record:
                raise ValueError(
                    f"invalid exact-result record in {result_path}:{line_number}"
                )
            excluded_design_ids.add(str(record["design_id"]))

    allowed_n = set(args.n)
    manifest_rows = []
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        if (
            int(row["n"]) in allowed_n
            and str(row["design_id"]) not in excluded_design_ids
        ):
            manifest_rows.append(row)

    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "solver": (
            f"HiGHS {highspy.Highs().version()} through highspy "
            "with Cui/Reset MIP start"
        ),
        "parallel_workers": args.workers,
        "threads_per_worker": 1,
        "omp_num_threads": "1",
        "openblas_num_threads": "1",
        "mkl_num_threads": "1",
    }
    tasks = [
        {
            "manifest_row": row,
            "time_limit": args.override_time_limit or TIME_LIMITS[int(row["n"])],
        }
        for row in manifest_rows
    ]

    completed = 0
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(_solve_one, task): task for task in tasks}
            for future in as_completed(futures):
                record = future.result()
                record["environment"] = environment
                stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                stream.flush()
                completed += 1
                result = record["result"]
                print(
                    f"[{completed}/{len(tasks)}] {record['instance_id']}: "
                    f"status={result['status']}, objective={result['objective']}, "
                    f"gap={result['mip_gap']}",
                    flush=True,
                )
    print(
        json.dumps(
            {
                "instances": completed,
                "workers": args.workers,
                "threads_per_worker": 1,
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
