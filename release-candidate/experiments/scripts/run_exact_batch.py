from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
import scipy


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pcpssc.exact import solve_exact
from pcpssc.model import Instance


TIME_LIMITS = {30: 300, 60: 300, 90: 600, 120: 900, 150: 1200, 180: 1800}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, action="append", required=True)
    parser.add_argument("--override-time-limit", type=float)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"raw output is append-only; choose a new path: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    allowed_n = set(args.n)
    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line and int(json.loads(line)["n"]) in allowed_n
    ]
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "solver": "HiGHS through scipy.optimize.milp",
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        for index, manifest_row in enumerate(rows, start=1):
            instance = Instance.load(Path(manifest_row["path"]))
            time_limit = args.override_time_limit or TIME_LIMITS[instance.n]
            result = solve_exact(instance, time_limit)
            record = {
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
                "environment": environment,
            }
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
            print(f"[{index}/{len(rows)}] {instance.instance_id}: status={result.status}, objective={result.objective}, gap={result.mip_gap}")
    print(json.dumps({"instances": len(rows), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()

