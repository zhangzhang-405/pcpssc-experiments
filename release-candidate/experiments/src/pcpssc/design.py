from __future__ import annotations

from pathlib import Path
from typing import Any


N_LEVELS = (30, 60, 90, 120, 150, 180)
MASTER_SEEDS = (20260911, 20260912, 20260913, 20260914, 20260915)


# Eight fractional-factorial configurations. Every row is replicated with the
# five master seeds, giving 40 synthetic instances per n. The two cost models
# occur equally often; three-level factors occur either 2 or 3 times per block.
SYNTHETIC_CONFIGURATIONS: tuple[dict[str, Any], ...] = (
    dict(m_over_n=1.0, r_over_n=0.5, set_density="sparse", scenario_size="small", scenario_overlap=0.0, coverage_fraction=0.5, penalty_scale=0.5, cost_model="independent"),
    dict(m_over_n=2.0, r_over_n=1.0, set_density="medium", scenario_size="medium", scenario_overlap=0.25, coverage_fraction=0.75, penalty_scale=1.0, cost_model="size_correlated"),
    dict(m_over_n=3.0, r_over_n=1.5, set_density="dense", scenario_size="large", scenario_overlap=0.5, coverage_fraction=0.9, penalty_scale=2.0, cost_model="independent"),
    dict(m_over_n=1.0, r_over_n=1.5, set_density="sparse", scenario_size="large", scenario_overlap=0.25, coverage_fraction=0.75, penalty_scale=2.0, cost_model="size_correlated"),
    dict(m_over_n=2.0, r_over_n=0.5, set_density="medium", scenario_size="small", scenario_overlap=0.5, coverage_fraction=0.9, penalty_scale=0.5, cost_model="independent"),
    dict(m_over_n=3.0, r_over_n=1.0, set_density="dense", scenario_size="medium", scenario_overlap=0.0, coverage_fraction=0.5, penalty_scale=1.0, cost_model="size_correlated"),
    dict(m_over_n=1.0, r_over_n=1.0, set_density="medium", scenario_size="large", scenario_overlap=0.5, coverage_fraction=0.5, penalty_scale=2.0, cost_model="independent"),
    dict(m_over_n=3.0, r_over_n=0.5, set_density="dense", scenario_size="small", scenario_overlap=0.25, coverage_fraction=0.9, penalty_scale=1.0, cost_model="size_correlated"),
)


ORLIB_BASES: tuple[dict[str, Any], ...] = (
    dict(filename="scp41.txt", m_over_n=1.0),
    dict(filename="scpa1.txt", m_over_n=2.0),
    dict(filename="scpnre1.gz", m_over_n=3.0),
    dict(filename="scpcyc06.txt", m_over_n=1.0),
)


def synthetic_design() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for n in N_LEVELS:
        for configuration_index, configuration in enumerate(SYNTHETIC_CONFIGURATIONS):
            for replicate_index, seed in enumerate(MASTER_SEEDS):
                rows.append(
                    {
                        "design_id": f"syn-n{n}-c{configuration_index:02d}-rep{replicate_index:02d}",
                        "n": n,
                        "seed": seed,
                        **configuration,
                    }
                )
    return rows


def orlib_design(public_root: Path) -> list[dict[str, Any]]:
    scenario_sizes = ("small", "medium", "large", "small", "large")
    overlaps = (0.0, 0.25, 0.5, 0.5, 0.25)
    coverages = (0.5, 0.75, 0.9, 0.9, 0.75)
    penalties = (0.5, 1.0, 2.0, 1.0, 0.5)
    r_ratios = (0.5, 1.0, 1.5, 1.0, 1.5)
    rows: list[dict[str, Any]] = []
    for n in N_LEVELS:
        for base_index, base in enumerate(ORLIB_BASES):
            for replicate_index, seed in enumerate(MASTER_SEEDS):
                factor_index = (base_index + replicate_index) % len(MASTER_SEEDS)
                rows.append(
                    {
                        "design_id": f"orlib-n{n}-b{base_index:02d}-rep{replicate_index:02d}",
                        "base_path": public_root / base["filename"],
                        "n": n,
                        "m_over_n": base["m_over_n"],
                        "r_over_n": r_ratios[factor_index],
                        "scenario_size": scenario_sizes[factor_index],
                        "scenario_overlap": overlaps[factor_index],
                        "coverage_fraction": coverages[factor_index],
                        "penalty_scale": penalties[factor_index],
                        "seed": seed,
                    }
                )
    return rows


def validate_design() -> dict[str, int]:
    synthetic = synthetic_design()
    public = orlib_design(Path("."))
    expected_synthetic = len(N_LEVELS) * len(SYNTHETIC_CONFIGURATIONS) * len(MASTER_SEEDS)
    expected_public = len(N_LEVELS) * len(ORLIB_BASES) * len(MASTER_SEEDS)
    if len(synthetic) != expected_synthetic or len(public) != expected_public:
        raise AssertionError("design size mismatch")
    if len({row["design_id"] for row in synthetic + public}) != len(synthetic) + len(public):
        raise AssertionError("design identifiers are not unique")
    return {
        "synthetic": len(synthetic),
        "orlib_derived": len(public),
        "total": len(synthetic) + len(public),
    }

