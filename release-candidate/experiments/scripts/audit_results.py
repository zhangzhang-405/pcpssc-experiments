from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pcpssc.model import Instance, evaluate_solution


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-7 * max(1.0, abs(a), abs(b))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("approximations", type=Path)
    parser.add_argument("--exact", type=Path, action="append", default=[])
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--checksums-output", type=Path, required=True)
    args = parser.parse_args()
    for output in (args.audit_output, args.checksums_output):
        if output.exists():
            raise FileExistsError(f"refusing to overwrite audit output: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)

    failures: list[str] = []
    warnings: list[str] = []
    manifest_rows = read_jsonl(args.manifest)
    approximation_rows = read_jsonl(args.approximations)
    exact_rows = [row for path in args.exact for row in read_jsonl(path)]
    manifest_by_design = {str(row["design_id"]): row for row in manifest_rows}
    if len(manifest_by_design) != len(manifest_rows):
        failures.append("duplicate design_id in manifest")

    approximation_keys = [(str(row.get("design_id")), str(row.get("algorithm"))) for row in approximation_rows]
    if len(approximation_keys) != len(set(approximation_keys)):
        failures.append("duplicate (design_id, algorithm) in approximation results")
    exact_ids = [str(row.get("design_id")) for row in exact_rows]
    if len(exact_ids) != len(set(exact_ids)):
        failures.append("duplicate design_id across exact-result files")

    instance_cache: dict[str, Instance] = {}
    for design_id, row in manifest_by_design.items():
        instance = Instance.load(Path(row["path"]))
        instance_cache[design_id] = instance

    approximation_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for row, key in zip(approximation_rows, approximation_keys):
        approximation_lookup[key] = row
        design_id, algorithm = key
        if design_id not in manifest_by_design:
            failures.append(f"approximation result not in manifest: {design_id}")
            continue
        if algorithm not in {"cui", "reset"}:
            failures.append(f"unexpected algorithm: {algorithm}")
            continue
        manifest = manifest_by_design[design_id]
        instance = instance_cache[design_id]
        if row.get("instance_sha256") != manifest.get("sha256"):
            failures.append(f"approximation checksum mismatch: {design_id}/{algorithm}")
        result = row.get("result", {})
        checked = evaluate_solution(instance, result.get("selected_sets", []))
        if not checked["feasible"] or not result.get("feasible", False):
            failures.append(f"infeasible approximation: {design_id}/{algorithm}")
        if not close(float(checked["objective"]), float(result.get("objective"))):
            failures.append(f"approximation objective mismatch: {design_id}/{algorithm}")
        timings = row.get("runtime_seconds_all", [])
        if len(timings) != 5 or any(float(value) <= 0 for value in timings):
            failures.append(f"invalid timing repetitions: {design_id}/{algorithm}")
        environment = row.get("environment", {})
        for field in ("omp_num_threads", "openblas_num_threads", "mkl_num_threads"):
            if str(environment.get(field)) != "1":
                failures.append(f"non-single-thread approximation: {design_id}/{algorithm}/{field}")

    for design_id in manifest_by_design:
        for algorithm in ("cui", "reset"):
            if (design_id, algorithm) not in approximation_lookup:
                failures.append(f"missing approximation: {design_id}/{algorithm}")

    exact_lookup: dict[str, dict[str, Any]] = {}
    for row in exact_rows:
        design_id = str(row.get("design_id"))
        exact_lookup[design_id] = row
        if design_id not in manifest_by_design:
            failures.append(f"exact result not in manifest: {design_id}")
            continue
        manifest = manifest_by_design[design_id]
        instance = instance_cache[design_id]
        if row.get("instance_sha256") != manifest.get("sha256"):
            failures.append(f"exact checksum mismatch: {design_id}")
        result = row.get("result", {})
        if result.get("objective") is None or result.get("lower_bound") is None:
            failures.append(f"missing exact incumbent or lower bound: {design_id}")
            continue
        checked = evaluate_solution(instance, result.get("selected_sets", []))
        if not checked["feasible"] or not result.get("feasible", False):
            failures.append(f"infeasible exact incumbent: {design_id}")
        if not close(float(checked["objective"]), float(result["objective"])):
            failures.append(f"exact incumbent objective mismatch: {design_id}")
        if float(result["lower_bound"]) > float(result["objective"]) + 1e-7:
            failures.append(f"exact lower bound exceeds incumbent: {design_id}")
        if result.get("success") and abs(float(result.get("mip_gap", 0.0))) > 1e-8:
            failures.append(f"success record has nonzero gap: {design_id}")
        for algorithm in ("cui", "reset"):
            approx = approximation_lookup.get((design_id, algorithm))
            if approx and float(result["lower_bound"]) > float(approx["result"]["objective"]) + 1e-7:
                failures.append(f"lower bound exceeds {algorithm} objective: {design_id}")
        environment = row.get("environment", {})
        if int(environment.get("threads_per_worker", -1)) != 1:
            failures.append(f"exact worker is not single-threaded: {design_id}")

    missing_exact = sorted(set(manifest_by_design) - set(exact_lookup))
    if missing_exact:
        failures.append(f"missing exact results: {len(missing_exact)}")

    exact_status = Counter(
        "proved_optimal"
        if row["result"].get("success") and abs(float(row["result"].get("mip_gap", 0.0))) <= 1e-8
        else "not_proved"
        for row in exact_rows
    )
    source_files = [args.manifest, args.approximations, *args.exact]
    checksums = [
        {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "nonempty_lines": len(read_jsonl(path)),
        }
        for path in source_files
    ]
    report = {
        "audit_created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_count": len(manifest_rows),
        "approximation_count": len(approximation_rows),
        "exact_count": len(exact_rows),
        "exact_status_counts": dict(exact_status),
        "failure_count": len(failures),
        "warning_count": len(warnings),
        "failures": failures,
        "warnings": warnings,
        "source_files": checksums,
    }
    args.audit_output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.checksums_output.write_text(
        "".join(f"{item['sha256']}  {item['path']}\n" for item in checksums),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
