from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np

from .model import Instance, evaluate_solution


@dataclass(frozen=True)
class ApproximationResult:
    algorithm: str
    selected_sets: tuple[int, ...]
    objective: float
    set_cost: float
    penalty_cost: float
    covered_scenario_count: int
    feasible: bool
    runtime_seconds: float
    phase1_selected_count: int
    phase2_selected_count: int
    event_counts: dict[str, int]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _DualState:
    residual_requirements: np.ndarray
    marginal_contributions: np.ndarray
    dual_values: np.ndarray


def _incidence_matrices(instance: Instance) -> tuple[np.ndarray, np.ndarray]:
    set_matrix = np.zeros((instance.m, instance.n), dtype=np.int16)
    scenario_matrix = np.zeros((instance.r, instance.n), dtype=np.int16)
    for index, candidate in enumerate(instance.sets):
        set_matrix[index, list(candidate)] = 1
    for index, scenario in enumerate(instance.scenarios):
        scenario_matrix[index, list(scenario)] = 1
    return set_matrix, scenario_matrix


def _make_state(
    set_matrix: np.ndarray,
    scenario_matrix: np.ndarray,
    covered_elements: np.ndarray,
    selected_mask: np.ndarray,
) -> _DualState:
    residual_elements = scenario_matrix * (~covered_elements)[None, :]
    requirements = residual_elements.sum(axis=1, dtype=np.int32)
    contributions = residual_elements @ set_matrix.T
    contributions[:, selected_mask] = 0
    return _DualState(
        residual_requirements=requirements,
        marginal_contributions=contributions.astype(np.int16, copy=False),
        dual_values=np.zeros(scenario_matrix.shape[0], dtype=float),
    )


def _minimum_index(values: np.ndarray, eligible: np.ndarray, tolerance: float) -> tuple[int | None, float]:
    indices = np.flatnonzero(eligible & np.isfinite(values))
    if len(indices) == 0:
        return None, float("inf")
    minimum = float(np.min(values[indices]))
    tied = indices[np.abs(values[indices] - minimum) <= tolerance]
    return int(tied[0]), minimum


def _run_dual_algorithm(
    instance: Instance,
    *,
    algorithm_name: str,
    reset_removed_scenarios: bool,
    tolerance: float,
    cross_event_priority: str,
) -> ApproximationResult:
    """Run a history-aware primal-dual algorithm.

    With ``reset_removed_scenarios=False`` this is the mathematically consistent
    full-dual interpretation of Cui et al.'s algorithm. With it set to ``True``
    this follows the reset algorithm in ``PC-PSSC.tex``.
    """
    instance.validate()
    if cross_event_priority not in {"set", "penalty"}:
        raise ValueError("cross_event_priority must be 'set' or 'penalty'")
    started = perf_counter()
    set_matrix, scenario_matrix = _incidence_matrices(instance)
    selected_mask = np.zeros(instance.m, dtype=bool)
    covered_elements = np.zeros(instance.n, dtype=bool)
    selected_order: list[int] = []
    set_lhs = np.zeros(instance.m, dtype=float)
    penalty_lhs_raw = np.zeros(instance.r, dtype=float)
    eta = 0.0
    states: list[_DualState] = [
        _make_state(set_matrix, scenario_matrix, covered_elements, selected_mask)
    ]
    active = np.ones(instance.r, dtype=bool)
    penalized = np.zeros(instance.r, dtype=bool)
    events = {
        "phase1_set": 0,
        "phase1_penalty": 0,
        "phase2_set": 0,
        "within_set_ties": 0,
        "within_penalty_ties": 0,
        "cross_event_ties": 0,
        "scenario_resets": 0,
    }

    def reset_scenarios(indices: np.ndarray) -> None:
        nonlocal set_lhs, penalty_lhs_raw
        if not reset_removed_scenarios:
            return
        for scenario_index in (int(x) for x in indices):
            for state in states:
                dual = state.dual_values[scenario_index]
                if abs(dual) > tolerance:
                    set_lhs -= state.marginal_contributions[scenario_index] * dual
                    penalty_lhs_raw[scenario_index] -= (
                        state.residual_requirements[scenario_index] * dual
                    )
                    state.dual_values[scenario_index] = 0.0
            events["scenario_resets"] += 1
        set_lhs[np.abs(set_lhs) <= tolerance] = 0.0
        penalty_lhs_raw[np.abs(penalty_lhs_raw) <= tolerance] = 0.0

    def advance_duals(delta: float) -> None:
        state = states[-1]
        requirements = state.residual_requirements
        increments = np.zeros(instance.r, dtype=float)
        indices = np.flatnonzero(active)
        increments[indices] = delta / requirements[indices]
        state.dual_values += increments
        set_lhs[:] += state.marginal_contributions.T @ increments
        penalty_lhs_raw[:] += requirements * increments

    def set_event_delta() -> tuple[int | None, float]:
        state = states[-1]
        requirements = state.residual_requirements.astype(float)
        rates = np.zeros(instance.m, dtype=float)
        indices = np.flatnonzero(active)
        if len(indices):
            rates = (
                state.marginal_contributions[indices].astype(float)
                / requirements[indices, None]
            ).sum(axis=0)
        slack = np.asarray(instance.costs, dtype=float) - set_lhs
        if np.any(slack[~selected_mask] < -10 * tolerance):
            raise RuntimeError("a set dual constraint is violated beyond tolerance")
        slack = np.maximum(slack, 0.0)
        values = np.full(instance.m, np.inf, dtype=float)
        eligible = (~selected_mask) & (rates > tolerance)
        values[eligible] = slack[eligible] / rates[eligible]
        index, minimum = _minimum_index(values, eligible, tolerance)
        if index is not None:
            tied = np.flatnonzero(eligible & (np.abs(values - minimum) <= tolerance))
            if len(tied) > 1:
                events["within_set_ties"] += 1
        return index, minimum

    def penalty_event_delta() -> tuple[int | None, float]:
        penalty_lhs = penalty_lhs_raw - eta
        slack = np.asarray(instance.penalties, dtype=float) - penalty_lhs
        if np.any(slack[active] < -10 * tolerance):
            raise RuntimeError("a penalty dual constraint is violated beyond tolerance")
        slack = np.maximum(slack, 0.0)
        index, minimum = _minimum_index(slack, active, tolerance)
        if index is not None:
            tied = np.flatnonzero(active & (np.abs(slack - minimum) <= tolerance))
            if len(tied) > 1:
                events["within_penalty_ties"] += 1
        return index, minimum

    def select_set(set_index: int) -> np.ndarray:
        selected_mask[set_index] = True
        selected_order.append(set_index)
        covered_elements[:] |= set_matrix[set_index].astype(bool)
        new_state = _make_state(
            set_matrix, scenario_matrix, covered_elements, selected_mask
        )
        states.append(new_state)
        return np.flatnonzero(active & (new_state.residual_requirements == 0))

    # Phase 1.
    while np.any(active):
        set_index, set_delta = set_event_delta()
        penalty_index, penalty_delta = penalty_event_delta()
        if not np.isfinite(min(set_delta, penalty_delta)):
            raise RuntimeError("no finite event is available in Phase 1")
        cross_event_tie = abs(set_delta - penalty_delta) <= tolerance
        if cross_event_tie:
            events["cross_event_ties"] += 1
        choose_set = (
            set_delta < penalty_delta - tolerance
            or (cross_event_tie and cross_event_priority == "set")
        )
        if choose_set:
            advance_duals(set_delta)
            newly_covered = select_set(int(set_index))
            active[newly_covered] = False
            reset_scenarios(newly_covered)
            events["phase1_set"] += 1
        else:
            advance_duals(penalty_delta)
            active[int(penalty_index)] = False
            penalized[int(penalty_index)] = True
            reset_scenarios(np.asarray([penalty_index], dtype=int))
            events["phase1_penalty"] += 1

    phase1_count = len(selected_order)
    covered_after_phase1 = int(np.sum(states[-1].residual_requirements == 0))

    # Phase 2. At the end of Phase 1, every uncovered scenario was penalized.
    if covered_after_phase1 < instance.k:
        active = states[-1].residual_requirements > 0
        while int(np.sum(states[-1].residual_requirements == 0)) < instance.k:
            set_index, delta = set_event_delta()
            if set_index is None or not np.isfinite(delta):
                raise RuntimeError("no finite set event is available in Phase 2")
            advance_duals(delta)
            eta += delta
            newly_covered = select_set(set_index)
            active[newly_covered] = False
            reset_scenarios(newly_covered)
            events["phase2_set"] += 1

    checked = evaluate_solution(instance, selected_order)
    runtime = perf_counter() - started
    return ApproximationResult(
        algorithm=algorithm_name,
        selected_sets=tuple(selected_order),
        objective=float(checked["objective"]),
        set_cost=float(checked["set_cost"]),
        penalty_cost=float(checked["penalty_cost"]),
        covered_scenario_count=int(checked["covered_scenario_count"]),
        feasible=bool(checked["feasible"]),
        runtime_seconds=runtime,
        phase1_selected_count=phase1_count,
        phase2_selected_count=len(selected_order) - phase1_count,
        event_counts=events,
        metadata={
            "dual_interpretation": "full_history",
            "reset_removed_scenarios": reset_removed_scenarios,
            "tie_policy": f"smallest_index_with_{cross_event_priority}_event_priority",
            "penalized_in_phase1": int(np.sum(penalized)),
        },
    )


def run_reset(
    instance: Instance,
    tolerance: float = 1e-9,
    *,
    cross_event_priority: str = "set",
) -> ApproximationResult:
    return _run_dual_algorithm(
        instance,
        algorithm_name="reset",
        reset_removed_scenarios=True,
        tolerance=tolerance,
        cross_event_priority=cross_event_priority,
    )


def run_cui_consistent(
    instance: Instance,
    tolerance: float = 1e-9,
    *,
    cross_event_priority: str = "set",
) -> ApproximationResult:
    return _run_dual_algorithm(
        instance,
        algorithm_name="cui",
        reset_removed_scenarios=False,
        tolerance=tolerance,
        cross_event_priority=cross_event_priority,
    )
