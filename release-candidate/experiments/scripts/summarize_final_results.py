from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def geometric_mean(values: pd.Series) -> float:
    values = values.dropna()
    if values.empty or (values <= 0).any():
        return math.nan
    return float(np.exp(np.log(values).mean()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("approximations", type=Path)
    parser.add_argument("--exact", type=Path, action="append", default=[])
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    instance_output = Path(str(args.output_prefix) + "_instances.csv")
    summary_output = Path(str(args.output_prefix) + "_summary.csv")
    for output in (instance_output, summary_output):
        if output.exists():
            raise FileExistsError(f"refusing to overwrite processed output: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)

    manifests = read_jsonl(args.manifest)
    approximations = read_jsonl(args.approximations)
    exact_rows = [row for path in args.exact for row in read_jsonl(path)]
    approx = {(row["design_id"], row["algorithm"]): row for row in approximations}
    exact = {row["design_id"]: row for row in exact_rows}
    if len(approx) != len(approximations) or len(exact) != len(exact_rows):
        raise RuntimeError("duplicate result key")

    combined: list[dict[str, Any]] = []
    for manifest in manifests:
        design_id = manifest["design_id"]
        cui = approx[(design_id, "cui")]
        reset = approx[(design_id, "reset")]
        exact_row = exact[design_id]
        exact_result = exact_row["result"]
        proved = bool(exact_result.get("success")) and abs(float(exact_result.get("mip_gap", 0.0))) <= 1e-8
        incumbent = float(exact_result["objective"])
        lower_bound = float(exact_result["lower_bound"])
        cui_objective = float(cui["result"]["objective"])
        reset_objective = float(reset["result"]["objective"])
        effective_upper = min(incumbent, cui_objective, reset_objective)
        optimum = incumbent if proved else math.nan
        tolerance = 1e-9 * max(1.0, cui_objective, reset_objective)
        winner = (
            "reset" if reset_objective < cui_objective - tolerance
            else "cui" if cui_objective < reset_objective - tolerance
            else "tie"
        )
        config = manifest.get("metadata", {}).get("config", {})

        def ratio_fields(prefix: str, value: float) -> dict[str, float]:
            lower = value / effective_upper
            upper = value / lower_bound if lower_bound > 0 else math.nan
            return {
                f"{prefix}_ratio": value / optimum if proved else math.nan,
                f"{prefix}_ratio_lower_bound": lower,
                f"{prefix}_ratio_upper_bound": upper,
                f"{prefix}_ratio_interval_width": upper - lower if np.isfinite(upper) else math.nan,
            }

        row = {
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
            "optimum_status": "proved_optimal" if proved else "time_limit_not_proved",
            "optimum_proved": proved,
            "optimum": optimum,
            "exact_lower_bound": lower_bound,
            "exact_incumbent": incumbent,
            "effective_upper_bound": effective_upper,
            "exact_gap": float(exact_result["mip_gap"]),
            "exact_runtime_seconds": float(exact_result["runtime_seconds"]),
            "exact_solver": exact_row.get("environment", {}).get("solver"),
            "exact_parallel_workers": exact_row.get("environment", {}).get("parallel_workers"),
            "cui_objective": cui_objective,
            "reset_objective": reset_objective,
            **ratio_fields("cui", cui_objective),
            **ratio_fields("reset", reset_objective),
            "cui_minus_reset_objective": cui_objective - reset_objective,
            "reset_over_cui_objective": reset_objective / cui_objective,
            "objective_winner": winner,
            "cui_runtime_seconds": float(cui["runtime_seconds_median"]),
            "reset_runtime_seconds": float(reset["runtime_seconds_median"]),
            "reset_over_cui_time": float(reset["runtime_seconds_median"]) / float(cui["runtime_seconds_median"]),
            "cui_cross_event_ties": int(cui["result"]["event_counts"]["cross_event_ties"]),
            "reset_cross_event_ties": int(reset["result"]["event_counts"]["cross_event_ties"]),
        }
        combined.append(row)

    frame = pd.DataFrame(combined)
    frame.to_csv(instance_output, index=False, encoding="utf-8-sig")
    summary_rows = []
    for (source, n), group in frame.groupby(["source", "n"], sort=True):
        proved_group = group[group["optimum_proved"]]
        summary_rows.append({
            "source": source,
            "n": n,
            "instance_count": len(group),
            "optimum_proved_count": int(group["optimum_proved"].sum()),
            "time_limit_not_proved_count": int((~group["optimum_proved"]).sum()),
            "reset_wins": int((group["objective_winner"] == "reset").sum()),
            "ties": int((group["objective_winner"] == "tie").sum()),
            "cui_wins": int((group["objective_winner"] == "cui").sum()),
            "cui_ratio_mean_proved": proved_group["cui_ratio"].mean(),
            "cui_ratio_geomean_proved": geometric_mean(proved_group["cui_ratio"]),
            "cui_ratio_median_proved": proved_group["cui_ratio"].median(),
            "cui_ratio_max_proved": proved_group["cui_ratio"].max(),
            "reset_ratio_mean_proved": proved_group["reset_ratio"].mean(),
            "reset_ratio_geomean_proved": geometric_mean(proved_group["reset_ratio"]),
            "reset_ratio_median_proved": proved_group["reset_ratio"].median(),
            "reset_ratio_max_proved": proved_group["reset_ratio"].max(),
            "cui_ratio_lower_mean_all": group["cui_ratio_lower_bound"].mean(),
            "cui_ratio_upper_mean_all": group["cui_ratio_upper_bound"].mean(),
            "reset_ratio_lower_mean_all": group["reset_ratio_lower_bound"].mean(),
            "reset_ratio_upper_mean_all": group["reset_ratio_upper_bound"].mean(),
            "cui_runtime_median": group["cui_runtime_seconds"].median(),
            "reset_runtime_median": group["reset_runtime_seconds"].median(),
            "reset_over_cui_time_median": group["reset_over_cui_time"].median(),
            "instances_with_cross_event_ties": int(((group["cui_cross_event_ties"] + group["reset_cross_event_ties"]) > 0).sum()),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(summary_output, index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))
    print(json.dumps({"instance_csv": str(instance_output), "summary_csv": str(summary_output)}, indent=2))


if __name__ == "__main__":
    main()
