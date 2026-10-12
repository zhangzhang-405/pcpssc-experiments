from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def completed_design_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    design_ids: set[str] = set()
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line:
            continue
        record = json.loads(line)
        if record.get("record_type") != "exact" or "design_id" not in record:
            raise ValueError(f"invalid exact record at {path}:{line_number}")
        design_id = str(record["design_id"])
        if design_id in design_ids:
            raise ValueError(f"duplicate design_id in {path}: {design_id}")
        design_ids.add(design_id)
    return design_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-results", type=Path, required=True)
    parser.add_argument("--expected", type=int, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--next-output", type=Path, required=True)
    parser.add_argument("--next-n", type=int, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--time-limit", type=float, required=True)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    args = parser.parse_args()

    if args.expected < 1 or args.poll_seconds <= 0:
        raise ValueError("expected and poll-seconds must be positive")
    if args.next_output.exists():
        raise FileExistsError(
            f"raw output is append-only; choose a new path: {args.next_output}"
        )

    while True:
        count = len(completed_design_ids(args.wait_results))
        print(f"waiting: {count}/{args.expected} complete", flush=True)
        if count == args.expected:
            break
        if count > args.expected:
            raise RuntimeError(
                f"expected {args.expected} records but found {count}: {args.wait_results}"
            )
        time.sleep(args.poll_seconds)

    time.sleep(15.0)
    runner = Path(__file__).with_name("run_exact_parallel.py")
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    command = [
        sys.executable,
        str(runner),
        str(args.manifest),
        str(args.next_output),
        "--n",
        str(args.next_n),
        "--workers",
        str(args.workers),
        "--override-time-limit",
        str(args.time_limit),
    ]
    print("starting next exact batch: " + " ".join(command), flush=True)
    completed = subprocess.run(command, env=environment, check=False)
    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
