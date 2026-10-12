from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


BOOTSTRAP_SEED = 20260912
BOOTSTRAP_REPLICATES = 10_000


def geometric_mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if len(values) == 0 or np.any(values <= 0):
        return math.nan
    return float(np.exp(np.mean(np.log(values))))


def group_rng(label: str) -> np.random.Generator:
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:8], "little")
    return np.random.default_rng((BOOTSTRAP_SEED + offset) % (2**63 - 1))


def bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    label: str,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return math.nan, math.nan
    rng = group_rng(label)
    results = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
    for index in range(BOOTSTRAP_REPLICATES):
        sample = values[rng.integers(0, len(values), len(values))]
        results[index] = statistic(sample)
    return tuple(float(x) for x in np.quantile(results, [0.025, 0.975]))


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    differences = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if np.all(np.abs(differences) <= 1e-12):
        return 1.0
    return float(wilcoxon(differences, zero_method="wilcox", alternative="two-sided", method="auto").pvalue)


def holm_adjust(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(count, dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (count - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def quality_row(group: pd.DataFrame, label: str, source: str, n_value: str | int) -> dict[str, object]:
    proved = group[group["optimum_proved"]]
    relative_improvement = (group["cui_objective"] - group["reset_objective"]) / group["cui_objective"]
    strict_difference = proved["cui_ratio"] - proved["reset_ratio"]
    improvement_ci = bootstrap_ci(relative_improvement.to_numpy(), np.mean, label + ":quality-improvement")
    strict_ci = bootstrap_ci(strict_difference.to_numpy(), np.mean, label + ":strict-difference")
    return {
        "source": source,
        "n": n_value,
        "instance_count": len(group),
        "optimum_proved_count": int(group["optimum_proved"].sum()),
        "optimum_proved_fraction": float(group["optimum_proved"].mean()),
        "reset_wins": int((group["objective_winner"] == "reset").sum()),
        "ties": int((group["objective_winner"] == "tie").sum()),
        "cui_wins": int((group["objective_winner"] == "cui").sum()),
        "reset_relative_improvement_mean_all": float(relative_improvement.mean()),
        "reset_relative_improvement_median_all": float(relative_improvement.median()),
        "reset_relative_improvement_mean_ci95_low": improvement_ci[0],
        "reset_relative_improvement_mean_ci95_high": improvement_ci[1],
        "cui_ratio_mean_proved": float(proved["cui_ratio"].mean()),
        "cui_ratio_median_proved": float(proved["cui_ratio"].median()),
        "cui_ratio_geomean_proved": geometric_mean(proved["cui_ratio"].to_numpy()),
        "cui_ratio_max_proved": float(proved["cui_ratio"].max()),
        "reset_ratio_mean_proved": float(proved["reset_ratio"].mean()),
        "reset_ratio_median_proved": float(proved["reset_ratio"].median()),
        "reset_ratio_geomean_proved": geometric_mean(proved["reset_ratio"].to_numpy()),
        "reset_ratio_max_proved": float(proved["reset_ratio"].max()),
        "mean_strict_ratio_difference_cui_minus_reset": float(strict_difference.mean()),
        "mean_strict_ratio_difference_ci95_low": strict_ci[0],
        "mean_strict_ratio_difference_ci95_high": strict_ci[1],
        "cui_ratio_lower_mean_all": float(group["cui_ratio_lower_bound"].mean()),
        "cui_ratio_upper_mean_all": float(group["cui_ratio_upper_bound"].mean()),
        "reset_ratio_lower_mean_all": float(group["reset_ratio_lower_bound"].mean()),
        "reset_ratio_upper_mean_all": float(group["reset_ratio_upper_bound"].mean()),
        "paired_objective_wilcoxon_p_two_sided": paired_wilcoxon(group["cui_objective"].to_numpy(), group["reset_objective"].to_numpy()),
    }


def runtime_row(group: pd.DataFrame, label: str, source: str, n_value: str | int) -> dict[str, object]:
    cui = group["cui_runtime_seconds"].to_numpy(dtype=float)
    reset = group["reset_runtime_seconds"].to_numpy(dtype=float)
    ratio = reset / cui
    ratio_ci = bootstrap_ci(ratio, geometric_mean, label + ":runtime-ratio")
    tolerance = 1e-9 * np.maximum(1.0, np.maximum(cui, reset))
    return {
        "source": source,
        "n": n_value,
        "instance_count": len(group),
        "cui_runtime_median_seconds": float(np.median(cui)),
        "cui_runtime_q1_seconds": float(np.quantile(cui, 0.25)),
        "cui_runtime_q3_seconds": float(np.quantile(cui, 0.75)),
        "cui_runtime_geomean_seconds": geometric_mean(cui),
        "reset_runtime_median_seconds": float(np.median(reset)),
        "reset_runtime_q1_seconds": float(np.quantile(reset, 0.25)),
        "reset_runtime_q3_seconds": float(np.quantile(reset, 0.75)),
        "reset_runtime_geomean_seconds": geometric_mean(reset),
        "reset_over_cui_time_median": float(np.median(ratio)),
        "reset_over_cui_time_geomean": geometric_mean(ratio),
        "reset_over_cui_time_geomean_ci95_low": ratio_ci[0],
        "reset_over_cui_time_geomean_ci95_high": ratio_ci[1],
        "reset_faster_count": int(np.sum(reset < cui - tolerance)),
        "runtime_tie_count": int(np.sum(np.abs(reset - cui) <= tolerance)),
        "cui_faster_count": int(np.sum(cui < reset - tolerance)),
        "paired_runtime_wilcoxon_p_two_sided": paired_wilcoxon(cui, reset),
    }


def add_holm(frame: pd.DataFrame, raw_column: str, adjusted_column: str) -> None:
    frame[adjusted_column] = holm_adjust(frame[raw_column].astype(float).tolist())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("instances_csv", type=Path)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    outputs = {
        "quality_by_source_n": Path(str(args.output_prefix) + "_quality_by_source_n.csv"),
        "quality_overall": Path(str(args.output_prefix) + "_quality_overall.csv"),
        "runtime_by_source_n": Path(str(args.output_prefix) + "_runtime_by_source_n.csv"),
        "runtime_overall": Path(str(args.output_prefix) + "_runtime_overall.csv"),
        "report": Path(str(args.output_prefix) + "_report.json"),
    }
    for output in outputs.values():
        if output.exists():
            raise FileExistsError(f"refusing to overwrite analysis output: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.instances_csv)
    if len(data) != 360 or data["design_id"].nunique() != 360:
        raise RuntimeError("expected 360 unique instance rows")
    data["optimum_proved"] = data["optimum_proved"].astype(bool)

    quality_source_n = pd.DataFrame([
        quality_row(group, f"{source}:n={n}", str(source), int(n))
        for (source, n), group in data.groupby(["source", "n"], sort=True)
    ])
    runtime_source_n = pd.DataFrame([
        runtime_row(group, f"{source}:n={n}", str(source), int(n))
        for (source, n), group in data.groupby(["source", "n"], sort=True)
    ])
    add_holm(quality_source_n, "paired_objective_wilcoxon_p_two_sided", "paired_objective_wilcoxon_p_holm_12_groups")
    add_holm(runtime_source_n, "paired_runtime_wilcoxon_p_two_sided", "paired_runtime_wilcoxon_p_holm_12_groups")

    overall_groups = [("all", data)] + [(str(source), group) for source, group in data.groupby("source", sort=True)]
    quality_overall = pd.DataFrame([
        quality_row(group, f"overall:{source}", source, "all") for source, group in overall_groups
    ])
    runtime_overall = pd.DataFrame([
        runtime_row(group, f"overall:{source}", source, "all") for source, group in overall_groups
    ])

    quality_source_n.to_csv(outputs["quality_by_source_n"], index=False, encoding="utf-8-sig")
    quality_overall.to_csv(outputs["quality_overall"], index=False, encoding="utf-8-sig")
    runtime_source_n.to_csv(outputs["runtime_by_source_n"], index=False, encoding="utf-8-sig")
    runtime_overall.to_csv(outputs["runtime_overall"], index=False, encoding="utf-8-sig")

    primary_wins = data["objective_winner"].value_counts().to_dict()
    report = {
        "input": str(args.instances_csv),
        "instance_count": len(data),
        "optimum_proved_count": int(data["optimum_proved"].sum()),
        "not_proved_count": int((~data["optimum_proved"]).sum()),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_unit": "paired instance",
        "runtime_unit": "per-instance median of five formal single-thread repetitions",
        "wilcoxon_alternative": "two-sided",
        "multiple_testing": "Holm correction over the 12 source-by-n groups, separately for quality and runtime",
        "primary_objective_wins": primary_wins,
        "outputs": {name: str(path) for name, path in outputs.items() if name != "report"},
    }
    outputs["report"].write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(quality_overall.to_string(index=False))
    print(runtime_overall.to_string(index=False))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
