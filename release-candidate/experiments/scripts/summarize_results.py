from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _geometric_mean(values: pd.Series) -> float:
    positive = values.dropna()
    if positive.empty or (positive <= 0).any():
        return math.nan
    return float(np.exp(np.log(positive).mean()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("approximations", type=Path)
    parser.add_argument("--exact", type=Path, action="append", default=[])
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    instance_output = Path(str(args.output_prefix) + "_instances.csv")
    summary_output = Path(str(args.output_prefix) + "_summary.csv")
    for path in (instance_output, summary_output):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite processed output: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)

    manifest_rows = _read_jsonl(args.manifest)
    approximation_rows = _read_jsonl(args.approximations)
    exact_rows = [row for path in args.exact for row in _read_jsonl(path)]
    approximation_lookup = {
        (row["design_id"], row["algorithm"]): row for row in approximation_rows
    }
    exact_lookup = {row["design_id"]: row for row in exact_rows}
    if len(approximation_lookup) != len(approximation_rows):
        raise RuntimeError("duplicate approximation result key")
    if len(exact_lookup) != len(exact_rows):
        raise RuntimeError("duplicate exact result key")

    combined = []
    for manifest in manifest_rows:
        design_id = manifest["design_id"]
        cui = approximation_lookup.get((design_id, "cui"))
        reset = approximation_lookup.get((design_id, "reset"))
        if cui is None or reset is None:
            raise RuntimeError(f"missing approximation record for {design_id}")
        exact = exact_lookup.get(design_id)
        exact_result = exact["result"] if exact else {}
        optimum_proved = bool(exact_result.get("success", False)) and (
            exact_result.get("mip_gap") is None
            or abs(float(exact_result["mip_gap"])) <= 1e-8
        )
        optimum = float(exact_result["objective"]) if optimum_proved else math.nan
        cui_objective = float(cui["result"]["objective"])
        reset_objective = float(reset["result"]["objective"])
        config = manifest.get("metadata", {}).get("config", {})
        tolerance = 1e-9 * max(1.0, abs(cui_objective), abs(reset_objective))
        winner = (
            "reset"
            if reset_objective < cui_objective - tolerance
            else "cui"
            if cui_objective < reset_objective - tolerance
            else "tie"
        )
        combined.append(
            {
                "design_id": design_id,
                "instance_id": manifest["instance_id"],
                "source": manifest["source"],
                "n": manifest["n"],
                "m": manifest["m"],
                "r": manifest["r"],
                "k": manifest["k"],
                "f": manifest["f"],
                "F": manifest["F"],
                "F_over_f": manifest["F_over_f"],
                "m_over_n": config.get("m_over_n"),
                "r_over_n": config.get("r_over_n"),
                "scenario_size": config.get("scenario_size"),
                "scenario_overlap": config.get("scenario_overlap"),
                "coverage_fraction": config.get("coverage_fraction"),
                "penalty_scale": config.get("penalty_scale"),
                "cost_model": config.get("cost_model"),
                "seed": config.get("seed"),
                "optimum_proved": optimum_proved,
                "optimum": optimum,
                "exact_lower_bound": exact_result.get("lower_bound"),
                "exact_gap": exact_result.get("mip_gap"),
                "exact_runtime_seconds": exact_result.get("runtime_seconds"),
                "cui_objective": cui_objective,
                "reset_objective": reset_objective,
                "cui_ratio": cui_objective / optimum if optimum_proved else math.nan,
                "reset_ratio": reset_objective / optimum if optimum_proved else math.nan,
                "reset_over_cui_objective": reset_objective / cui_objective,
                "objective_winner": winner,
                "cui_runtime_seconds": cui["runtime_seconds_median"],
                "reset_runtime_seconds": reset["runtime_seconds_median"],
                "reset_over_cui_time": reset["runtime_seconds_median"]
                / cui["runtime_seconds_median"],
                "cui_cross_event_ties": cui["result"]["event_counts"]["cross_event_ties"],
                "reset_cross_event_ties": reset["result"]["event_counts"]["cross_event_ties"],
            }
        )

    frame = pd.DataFrame(combined)
    frame.to_csv(instance_output, index=False, encoding="utf-8-sig")
    summary_rows = []
    for (source, n), group in frame.groupby(["source", "n"], sort=True):
        exact_group = group[group["optimum_proved"]]
        summary_rows.append(
            {
                "source": source,
                "n": n,
                "instance_count": len(group),
                "optimum_proved_count": int(group["optimum_proved"].sum()),
                "reset_wins": int((group["objective_winner"] == "reset").sum()),
                "ties": int((group["objective_winner"] == "tie").sum()),
                "cui_wins": int((group["objective_winner"] == "cui").sum()),
                "cui_ratio_mean": exact_group["cui_ratio"].mean(),
                "cui_ratio_geomean": _geometric_mean(exact_group["cui_ratio"]),
                "cui_ratio_median": exact_group["cui_ratio"].median(),
                "cui_ratio_max": exact_group["cui_ratio"].max(),
                "reset_ratio_mean": exact_group["reset_ratio"].mean(),
                "reset_ratio_geomean": _geometric_mean(exact_group["reset_ratio"]),
                "reset_ratio_median": exact_group["reset_ratio"].median(),
                "reset_ratio_max": exact_group["reset_ratio"].max(),
                "cui_runtime_median": group["cui_runtime_seconds"].median(),
                "reset_runtime_median": group["reset_runtime_seconds"].median(),
                "reset_over_cui_time_median": group["reset_over_cui_time"].median(),
                "instances_with_cross_event_ties": int(
                    ((group["cui_cross_event_ties"] + group["reset_cross_event_ties"]) > 0).sum()
                ),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(summary_output, index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))
    print(json.dumps({"instance_csv": str(instance_output), "summary_csv": str(summary_output)}, indent=2))


if __name__ == "__main__":
    main()

