from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pcpssc.algorithms import run_cui_consistent, run_reset
from pcpssc.exact import solve_exact
from pcpssc.generator import SyntheticConfig, generate_synthetic


def main() -> None:
    failures = []
    summaries = []
    case_index = 0
    for n in (12, 18):
        for density in ("sparse", "medium", "dense"):
            for scenario_size in ("small", "medium", "large"):
                for penalty_scale in (0.1, 0.5):
                    case_index += 1
                    instance = generate_synthetic(
                        SyntheticConfig(
                            n=n,
                            m_over_n=2.0,
                            r_over_n=1.0,
                            set_density=density,
                            scenario_size=scenario_size,
                            scenario_overlap=0.25,
                            coverage_fraction=0.9,
                            penalty_scale=penalty_scale,
                            cost_model="independent",
                            seed=20260911 + case_index,
                        )
                    )
                    optimum = solve_exact(instance, 30.0)
                    results = [run_cui_consistent(instance), run_reset(instance)]
                    reasons = []
                    if not optimum.success or optimum.objective is None:
                        reasons.append("exact solve failed")
                    for result in results:
                        if not result.feasible:
                            reasons.append(f"{result.algorithm} infeasible")
                        if optimum.objective is not None and result.objective + 1e-7 < optimum.objective:
                            reasons.append(f"{result.algorithm} objective below OPT")
                    summaries.append(
                        {
                            "instance_id": instance.instance_id,
                            "opt": optimum.objective,
                            "cui": results[0].objective,
                            "reset": results[1].objective,
                            "cui_phase2": results[0].phase2_selected_count,
                            "reset_phase2": results[1].phase2_selected_count,
                            "cui_penalty_events": results[0].event_counts["phase1_penalty"],
                            "reset_penalty_events": results[1].event_counts["phase1_penalty"],
                            "cross_ties": results[0].event_counts["cross_event_ties"]
                            + results[1].event_counts["cross_event_ties"],
                        }
                    )
                    if reasons:
                        failures.append({"instance_id": instance.instance_id, "reasons": reasons})
    report = {
        "case_count": len(summaries),
        "failure_count": len(failures),
        "cases_using_phase2": sum(
            row["cui_phase2"] > 0 or row["reset_phase2"] > 0 for row in summaries
        ),
        "cases_with_penalty_events": sum(
            row["cui_penalty_events"] > 0 or row["reset_penalty_events"] > 0
            for row in summaries
        ),
        "cross_event_ties": sum(row["cross_ties"] for row in summaries),
        "failures": failures,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

