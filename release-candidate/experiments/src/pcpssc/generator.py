from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .model import Instance


@dataclass(frozen=True)
class SyntheticConfig:
    n: int
    m_over_n: float
    r_over_n: float
    set_density: str
    scenario_size: str
    scenario_overlap: float
    coverage_fraction: float
    penalty_scale: float
    cost_model: str
    seed: int


SET_DENSITY_RANGES = {
    "sparse": (0.03, 0.08),
    "medium": (0.08, 0.18),
    "dense": (0.18, 0.35),
}
SCENARIO_SIZE_RANGES = {
    "small": (0.03, 0.08),
    "medium": (0.08, 0.20),
    "large": (0.20, 0.40),
}


def _integer_range(n: int, fractions: tuple[float, float], minimum: int) -> tuple[int, int]:
    low = max(minimum, math.ceil(fractions[0] * n))
    high = max(low, math.ceil(fractions[1] * n))
    return low, min(n, high)


def _sample_unique_subsets(
    rng: np.random.Generator,
    n: int,
    count: int,
    size_range: tuple[int, int],
) -> list[set[int]]:
    maximum_possible = sum(math.comb(n, size) for size in range(size_range[0], size_range[1] + 1))
    if count > maximum_possible:
        raise ValueError("requested more unique subsets than the size range permits")
    result: list[set[int]] = []
    seen: set[tuple[int, ...]] = set()
    attempts = 0
    while len(result) < count:
        attempts += 1
        if attempts > max(10_000, 100 * count):
            raise RuntimeError("could not sample the requested number of unique subsets")
        size = int(rng.integers(size_range[0], size_range[1] + 1))
        values = tuple(sorted(int(x) for x in rng.choice(n, size=size, replace=False)))
        if values not in seen:
            seen.add(values)
            result.append(set(values))
    return result


def _repair_uncovered_elements(
    rng: np.random.Generator, n: int, candidates: list[set[int]]
) -> int:
    covered = set().union(*candidates)
    missing = sorted(set(range(n)) - covered)
    for element in missing:
        candidates[int(rng.integers(0, len(candidates)))].add(element)
    return len(missing)


def _deduplicate_and_refill_sets(
    rng: np.random.Generator,
    n: int,
    candidates: list[set[int]],
    target_count: int,
    size_range: tuple[int, int],
) -> list[set[int]]:
    unique = {tuple(sorted(candidate)): candidate for candidate in candidates}
    result = list(unique.values())
    seen = set(unique)
    while len(result) < target_count:
        size = int(rng.integers(size_range[0], size_range[1] + 1))
        values = tuple(sorted(int(x) for x in rng.choice(n, size=size, replace=False)))
        if values not in seen:
            seen.add(values)
            result.append(set(values))
    return result


def _generate_scenarios(
    rng: np.random.Generator,
    n: int,
    r: int,
    size_range: tuple[int, int],
    overlap: float,
) -> list[set[int]]:
    if not 0.0 <= overlap < 1.0:
        raise ValueError("scenario overlap must lie in [0, 1)")
    core_size = min(n, max(1, math.ceil(overlap * size_range[1]))) if overlap else 0
    core = set(int(x) for x in rng.choice(n, size=core_size, replace=False))
    scenarios: list[set[int]] = []
    seen: set[tuple[int, ...]] = set()
    attempts = 0
    while len(scenarios) < r:
        attempts += 1
        if attempts > max(10_000, 100 * r):
            raise RuntimeError("could not generate enough unique scenarios")
        size = int(rng.integers(size_range[0], size_range[1] + 1))
        core_take = min(len(core), int(math.floor(overlap * size)))
        chosen = set()
        if core_take:
            chosen.update(int(x) for x in rng.choice(sorted(core), size=core_take, replace=False))
        available = sorted(set(range(n)) - chosen)
        chosen.update(int(x) for x in rng.choice(available, size=size - len(chosen), replace=False))
        key = tuple(sorted(chosen))
        if key not in seen:
            seen.add(key)
            scenarios.append(chosen)
    return scenarios


def _greedy_cover_cost(
    scenario: set[int], candidates: list[set[int]], costs: list[float]
) -> float:
    uncovered = set(scenario)
    total = 0.0
    available = set(range(len(candidates)))
    while uncovered:
        choices = []
        for index in available:
            gain = len(candidates[index] & uncovered)
            if gain:
                choices.append((costs[index] / gain, costs[index], index, gain))
        if not choices:
            raise RuntimeError("scenario cannot be covered by the candidate sets")
        _, cost, index, _ = min(choices)
        total += cost
        uncovered.difference_update(candidates[index])
        available.remove(index)
    return total


def generate_synthetic(config: SyntheticConfig) -> Instance:
    if config.set_density not in SET_DENSITY_RANGES:
        raise ValueError(f"unknown set density: {config.set_density}")
    if config.scenario_size not in SCENARIO_SIZE_RANGES:
        raise ValueError(f"unknown scenario size: {config.scenario_size}")
    if config.cost_model not in {"independent", "size_correlated"}:
        raise ValueError(f"unknown cost model: {config.cost_model}")
    if not 0.0 <= config.coverage_fraction <= 1.0:
        raise ValueError("coverage fraction must lie in [0, 1]")

    seed_sequence = np.random.SeedSequence(config.seed)
    child_sequences = seed_sequence.spawn(4)
    set_rng, cost_rng, scenario_rng, penalty_rng = [
        np.random.default_rng(child) for child in child_sequences
    ]
    derived_seeds = [int(child.generate_state(1)[0]) for child in child_sequences]

    n = config.n
    m = max(1, math.ceil(config.m_over_n * n))
    r = max(1, math.ceil(config.r_over_n * n))
    set_size_range = _integer_range(n, SET_DENSITY_RANGES[config.set_density], 2)
    scenario_size_range = _integer_range(n, SCENARIO_SIZE_RANGES[config.scenario_size], 1)

    candidates = _sample_unique_subsets(set_rng, n, m, set_size_range)
    repair_count = _repair_uncovered_elements(set_rng, n, candidates)
    candidates = _deduplicate_and_refill_sets(set_rng, n, candidates, m, set_size_range)

    if config.cost_model == "independent":
        costs = [float(x) for x in cost_rng.integers(1, 101, size=m)]
    else:
        costs = [
            float(max(1, round(10 + 90 * len(candidate) / n + cost_rng.uniform(-5, 5))))
            for candidate in candidates
        ]

    scenarios = _generate_scenarios(
        scenario_rng, n, r, scenario_size_range, config.scenario_overlap
    )
    estimated_costs = [
        _greedy_cover_cost(scenario, candidates, costs) for scenario in scenarios
    ]
    penalties = [
        float(max(1, round(config.penalty_scale * estimate * penalty_rng.uniform(0.8, 1.2))))
        for estimate in estimated_costs
    ]
    k = math.ceil(config.coverage_fraction * r)
    instance_id = (
        f"syn_n{n}_m{m}_r{r}_{config.set_density}_{config.scenario_size}_"
        f"ov{config.scenario_overlap:g}_k{config.coverage_fraction:g}_"
        f"p{config.penalty_scale:g}_{config.cost_model}_seed{config.seed}"
    )
    instance = Instance(
        instance_id=instance_id,
        n=n,
        sets=tuple(frozenset(candidate) for candidate in candidates),
        costs=tuple(costs),
        scenarios=tuple(frozenset(scenario) for scenario in scenarios),
        penalties=tuple(penalties),
        k=k,
        source="synthetic",
        metadata={
            "generator": "synthetic_v1",
            "config": {
                "n": config.n,
                "m_over_n": config.m_over_n,
                "r_over_n": config.r_over_n,
                "set_density": config.set_density,
                "scenario_size": config.scenario_size,
                "scenario_overlap": config.scenario_overlap,
                "coverage_fraction": config.coverage_fraction,
                "penalty_scale": config.penalty_scale,
                "cost_model": config.cost_model,
                "seed": config.seed,
            },
            "derived_seeds": {
                "sets": derived_seeds[0],
                "costs": derived_seeds[1],
                "scenarios": derived_seeds[2],
                "penalties": derived_seeds[3],
            },
            "uncovered_element_repairs": repair_count,
        },
    )
    instance.validate()
    return instance

