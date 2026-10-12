from __future__ import annotations

from dataclasses import asdict, dataclass, field
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class Instance:
    instance_id: str
    n: int
    sets: tuple[frozenset[int], ...]
    costs: tuple[float, ...]
    scenarios: tuple[frozenset[int], ...]
    penalties: tuple[float, ...]
    k: int
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def m(self) -> int:
        return len(self.sets)

    @property
    def r(self) -> int:
        return len(self.scenarios)

    def validate(self) -> None:
        if self.n <= 0:
            raise ValueError("n must be positive")
        if self.m == 0 or self.r == 0:
            raise ValueError("sets and scenarios must be nonempty")
        if len(self.costs) != self.m:
            raise ValueError("one cost is required per candidate set")
        if len(self.penalties) != self.r:
            raise ValueError("one penalty is required per scenario")
        if not 0 <= self.k <= self.r:
            raise ValueError("k must lie in [0, r]")
        universe = set(range(self.n))
        if any(not candidate or not candidate <= universe for candidate in self.sets):
            raise ValueError("every candidate set must be a nonempty subset of U")
        if any(not scenario or not scenario <= universe for scenario in self.scenarios):
            raise ValueError("every scenario must be a nonempty subset of U")
        if set().union(*self.sets) != universe:
            raise ValueError("the candidate sets must cover U")
        if len(set(self.sets)) != self.m:
            raise ValueError("duplicate candidate sets are not allowed")
        if len(set(self.scenarios)) != self.r:
            raise ValueError("duplicate scenarios are not allowed")
        if any(cost < 0 for cost in self.costs):
            raise ValueError("set costs must be nonnegative")
        if any(penalty < 0 for penalty in self.penalties):
            raise ValueError("scenario penalties must be nonnegative")

    def structural_metrics(self) -> dict[str, float | int]:
        frequencies = [0] * self.n
        for candidate in self.sets:
            for element in candidate:
                frequencies[element] += 1
        f_value = max(frequencies)
        intersections = [
            sum(bool(candidate & scenario) for candidate in self.sets)
            for scenario in self.scenarios
        ]
        F_value = max(intersections)
        return {
            "n": self.n,
            "m": self.m,
            "r": self.r,
            "k": self.k,
            "f": f_value,
            "F": F_value,
            "F_over_f": F_value / f_value,
            "mean_set_size": sum(map(len, self.sets)) / self.m,
            "mean_scenario_size": sum(map(len, self.scenarios)) / self.r,
        }

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "instance_id": self.instance_id,
            "n": self.n,
            "sets": [sorted(candidate) for candidate in self.sets],
            "costs": list(self.costs),
            "scenarios": [sorted(scenario) for scenario in self.scenarios],
            "penalties": list(self.penalties),
            "k": self.k,
            "source": self.source,
            "metadata": self.metadata,
            "metrics": self.structural_metrics(),
        }

    def save(self, path: Path) -> str:
        self.validate()
        encoded = json.dumps(
            self.to_payload(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".gz":
            with gzip.GzipFile(
                filename=str(path), mode="wb", compresslevel=6, mtime=0
            ) as stream:
                stream.write(encoded)
        else:
            path.write_bytes(encoded)
        return digest

    @classmethod
    def load(cls, path: Path) -> "Instance":
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as stream:
                payload = json.loads(stream.read().decode("utf-8"))
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
        instance = cls(
            instance_id=payload["instance_id"],
            n=int(payload["n"]),
            sets=tuple(frozenset(values) for values in payload["sets"]),
            costs=tuple(float(value) for value in payload["costs"]),
            scenarios=tuple(frozenset(values) for values in payload["scenarios"]),
            penalties=tuple(float(value) for value in payload["penalties"]),
            k=int(payload["k"]),
            source=payload["source"],
            metadata=payload.get("metadata", {}),
        )
        instance.validate()
        return instance


@dataclass(frozen=True)
class Solution:
    algorithm: str
    selected_sets: tuple[int, ...]
    runtime_seconds: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def evaluate_solution(instance: Instance, selected_sets: Iterable[int]) -> dict[str, Any]:
    selected = tuple(sorted(set(int(index) for index in selected_sets)))
    if any(index < 0 or index >= instance.m for index in selected):
        raise ValueError("selected-set index outside [0, m)")
    covered_elements: set[int] = set()
    for index in selected:
        covered_elements.update(instance.sets[index])
    covered_scenarios = tuple(
        index
        for index, scenario in enumerate(instance.scenarios)
        if scenario <= covered_elements
    )
    uncovered_scenarios = tuple(
        index for index in range(instance.r) if index not in set(covered_scenarios)
    )
    set_cost = sum(instance.costs[index] for index in selected)
    penalty_cost = sum(instance.penalties[index] for index in uncovered_scenarios)
    return {
        "selected_sets": selected,
        "covered_scenarios": covered_scenarios,
        "uncovered_scenarios": uncovered_scenarios,
        "covered_scenario_count": len(covered_scenarios),
        "feasible": len(covered_scenarios) >= instance.k,
        "set_cost": set_cost,
        "penalty_cost": penalty_cost,
        "objective": set_cost + penalty_cost,
    }
