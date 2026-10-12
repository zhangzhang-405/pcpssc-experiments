from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pcpssc.algorithms import run_cui_consistent, run_reset
from pcpssc.model import Instance


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("approximations", type=Path)
    parser.add_argument("raw_output", type=Path)
    parser.add_argument("csv_output", type=Path)
    args = parser.parse_args()
    for output in (args.raw_output, args.csv_output):
        if output.exists():
            raise FileExistsError(f"refusing to overwrite sensitivity output: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)

    manifests = {row["design_id"]: row for row in read_jsonl(args.manifest)}
    primary_rows = read_jsonl(args.approximations)
    primary = {(row["design_id"], row["algorithm"]): row for row in primary_rows}
    affected = sorted({
        row["design_id"]
        for row in primary_rows
        if int(row["result"]["event_counts"]["cross_event_ties"]) > 0
    })
    records = []
    csv_rows = []
    functions = {"cui": run_cui_consistent, "reset": run_reset}
    for design_id in affected:
        manifest = manifests[design_id]
        instance = Instance.load(Path(manifest["path"]))
        for algorithm in ("cui", "reset"):
            sealed = primary[(design_id, algorithm)]
            reproduced = functions[algorithm](instance)
            if reproduced.selected_sets != tuple(sealed["result"]["selected_sets"]):
                raise RuntimeError(f"default tie policy did not reproduce selected sets: {design_id}/{algorithm}")
            if abs(reproduced.objective - float(sealed["result"]["objective"])) > 1e-7:
                raise RuntimeError(f"default tie policy did not reproduce objective: {design_id}/{algorithm}")
            alternative = functions[algorithm](instance, cross_event_priority="penalty")
            if not alternative.feasible:
                raise RuntimeError(f"alternative tie policy infeasible: {design_id}/{algorithm}")
            objective_delta = alternative.objective - reproduced.objective
            record = {
                "record_type": "tie_sensitivity",
                "run_started_utc": datetime.now(timezone.utc).isoformat(),
                "design_id": design_id,
                "instance_id": instance.instance_id,
                "instance_sha256": manifest["sha256"],
                "source": instance.source,
                "n": instance.n,
                "m": instance.m,
                "r": instance.r,
                "k": instance.k,
                "algorithm": algorithm,
                "primary_tie_policy": "smallest_index_with_set_event_priority",
                "alternative_tie_policy": "smallest_index_with_penalty_event_priority",
                "timing_use": False,
                "primary_result": asdict(reproduced),
                "alternative_result": asdict(alternative),
                "alternative_minus_primary_objective": objective_delta,
                "selected_sets_changed": alternative.selected_sets != reproduced.selected_sets,
            }
            records.append(record)
            csv_rows.append({
                "design_id": design_id,
                "instance_id": instance.instance_id,
                "source": instance.source,
                "n": instance.n,
                "algorithm": algorithm,
                "primary_cross_event_ties": reproduced.event_counts["cross_event_ties"],
                "alternative_cross_event_ties": alternative.event_counts["cross_event_ties"],
                "primary_objective": reproduced.objective,
                "alternative_objective": alternative.objective,
                "alternative_minus_primary_objective": objective_delta,
                "selected_sets_changed": alternative.selected_sets != reproduced.selected_sets,
                "primary_feasible": reproduced.feasible,
                "alternative_feasible": alternative.feasible,
            })

    with args.raw_output.open("x", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    fieldnames = list(csv_rows[0]) if csv_rows else ["design_id"]
    with args.csv_output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    report = {
        "affected_instance_count": len(affected),
        "record_count": len(records),
        "objectives_changed": sum(abs(row["alternative_minus_primary_objective"]) > 1e-7 for row in csv_rows),
        "selected_sets_changed": sum(bool(row["selected_sets_changed"]) for row in csv_rows),
        "raw_output": str(args.raw_output),
        "csv_output": str(args.csv_output),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
