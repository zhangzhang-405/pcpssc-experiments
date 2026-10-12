from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import math
from pathlib import Path

import numpy as np

from .generator import (
    SCENARIO_SIZE_RANGES,
    _generate_scenarios,
    _greedy_cover_cost,
    _integer_range,
)
from .model import Instance


@dataclass(frozen=True)
class OrlibSetCover:
    name: str
    row_count: int
    column_count: int
    costs: tuple[float, ...]
    columns: tuple[frozenset[int], ...]
    sha256: str


def _read_bytes(path: Path) -> bytes:
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rb") as stream:
            return stream.read()
    return path.read_bytes()


def load_orlib_set_cover(path: Path) -> OrlibSetCover:
    raw_file_bytes = path.read_bytes()
    decoded = _read_bytes(path).decode("ascii")
    tokens = iter(decoded.split())
    row_count = int(next(tokens))
    column_count = int(next(tokens))
    costs = tuple(float(next(tokens)) for _ in range(column_count))
    columns: list[set[int]] = [set() for _ in range(column_count)]
    for row in range(row_count):
        covering_count = int(next(tokens))
        for _ in range(covering_count):
            column = int(next(tokens)) - 1
            if not 0 <= column < column_count:
                raise ValueError(f"invalid one-based column index in {path}")
            columns[column].add(row)
    try:
        extra = next(tokens)
    except StopIteration:
        extra = None
    if extra is not None:
        raise ValueError(f"unexpected trailing token in {path}: {extra}")
    if set().union(*columns) != set(range(row_count)):
        raise ValueError(f"OR-Library instance does not cover all rows: {path}")
    return OrlibSetCover(
        name=path.stem.replace(".txt", ""),
        row_count=row_count,
        column_count=column_count,
        costs=costs,
        columns=tuple(frozenset(column) for column in columns),
        sha256=hashlib.sha256(raw_file_bytes).hexdigest(),
    )


def derive_pcpssc_instance(
    base: OrlibSetCover,
    *,
    n: int,
    m_over_n: float,
    r_over_n: float,
    scenario_size: str,
    scenario_overlap: float,
    coverage_fraction: float,
    penalty_scale: float,
    seed: int,
) -> Instance:
    if n > base.row_count:
        raise ValueError(f"requested n={n}, but {base.name} has only {base.row_count} rows")
    if scenario_size not in SCENARIO_SIZE_RANGES:
        raise ValueError(f"unknown scenario size: {scenario_size}")

    seed_sequence = np.random.SeedSequence(seed)
    row_sequence, column_sequence, scenario_sequence, penalty_sequence = seed_sequence.spawn(4)
    row_rng = np.random.default_rng(row_sequence)
    column_rng = np.random.default_rng(column_sequence)
    scenario_rng = np.random.default_rng(scenario_sequence)
    penalty_rng = np.random.default_rng(penalty_sequence)
    derived_seeds = [
        int(sequence.generate_state(1)[0])
        for sequence in (row_sequence, column_sequence, scenario_sequence, penalty_sequence)
    ]

    sampled_rows = sorted(int(x) for x in row_rng.choice(base.row_count, size=n, replace=False))
    row_mapping = {original: local for local, original in enumerate(sampled_rows)}

    # Restrict every original column to the sampled rows. If two restricted
    # columns become identical, retain the cheaper one (then the lower index).
    unique_columns: dict[frozenset[int], tuple[float, int]] = {}
    sampled_row_set = set(sampled_rows)
    for original_index, original_column in enumerate(base.columns):
        restricted_original = original_column & sampled_row_set
        if not restricted_original:
            continue
        restricted = frozenset(row_mapping[row] for row in restricted_original)
        candidate = (base.costs[original_index], original_index)
        previous = unique_columns.get(restricted)
        if previous is None or candidate < previous:
            unique_columns[restricted] = candidate

    structures = list(unique_columns)
    costs = [unique_columns[structure][0] for structure in structures]
    original_indices = [unique_columns[structure][1] for structure in structures]
    target_m = math.ceil(m_over_n * n)
    if len(structures) < target_m:
        raise ValueError(
            f"{base.name} yields only {len(structures)} distinct nonempty columns; "
            f"cannot select target m={target_m}"
        )

    row_to_columns: list[list[int]] = [[] for _ in range(n)]
    for index, structure in enumerate(structures):
        for row in structure:
            row_to_columns[row].append(index)
    if any(not indices for indices in row_to_columns):
        raise RuntimeError("restricted OR-Library columns fail to cover a sampled row")

    # Algorithm-independent randomized coverage-preserving column sampling.
    selected: set[int] = set()
    currently_covered: set[int] = set()
    for row in (int(x) for x in column_rng.permutation(n)):
        if row in currently_covered:
            continue
        choices = row_to_columns[row]
        chosen = int(column_rng.choice(choices))
        selected.add(chosen)
        currently_covered.update(structures[chosen])
    if len(selected) > target_m:
        raise RuntimeError("coverage-preserving seed columns exceed target m")
    remaining = sorted(set(range(len(structures))) - selected)
    fill_count = target_m - len(selected)
    if fill_count:
        selected.update(int(x) for x in column_rng.choice(remaining, size=fill_count, replace=False))
    selected_indices = sorted(selected)
    candidates = [set(structures[index]) for index in selected_indices]
    selected_costs = [float(costs[index]) for index in selected_indices]
    selected_original_columns = [int(original_indices[index]) for index in selected_indices]

    r = max(1, math.ceil(r_over_n * n))
    scenario_range = _integer_range(n, SCENARIO_SIZE_RANGES[scenario_size], 1)
    scenarios = _generate_scenarios(
        scenario_rng, n, r, scenario_range, scenario_overlap
    )
    estimated_costs = [
        _greedy_cover_cost(scenario, candidates, selected_costs)
        for scenario in scenarios
    ]
    penalties = [
        float(max(1.0, penalty_scale * estimate * penalty_rng.uniform(0.8, 1.2)))
        for estimate in estimated_costs
    ]
    k = math.ceil(coverage_fraction * r)
    instance_id = (
        f"orlib_{base.name}_n{n}_m{target_m}_r{r}_{scenario_size}_"
        f"ov{scenario_overlap:g}_k{coverage_fraction:g}_p{penalty_scale:g}_seed{seed}"
    )
    instance = Instance(
        instance_id=instance_id,
        n=n,
        sets=tuple(frozenset(candidate) for candidate in candidates),
        costs=tuple(selected_costs),
        scenarios=tuple(frozenset(scenario) for scenario in scenarios),
        penalties=tuple(penalties),
        k=k,
        source="orlib_derived",
        metadata={
            "generator": "orlib_derived_v1",
            "base_name": base.name,
            "base_sha256": base.sha256,
            "base_row_count": base.row_count,
            "base_column_count": base.column_count,
            "sampled_original_rows": sampled_rows,
            "selected_original_columns": selected_original_columns,
            "config": {
                "n": n,
                "m_over_n": m_over_n,
                "r_over_n": r_over_n,
                "scenario_size": scenario_size,
                "scenario_overlap": scenario_overlap,
                "coverage_fraction": coverage_fraction,
                "penalty_scale": penalty_scale,
                "seed": seed,
            },
            "derived_seeds": {
                "rows": derived_seeds[0],
                "columns": derived_seeds[1],
                "scenarios": derived_seeds[2],
                "penalties": derived_seeds[3],
            },
        },
    )
    instance.validate()
    return instance

