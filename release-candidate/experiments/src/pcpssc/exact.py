from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import highspy
from scipy.sparse import lil_matrix

from .algorithms import run_cui_consistent, run_reset
from .model import Instance, evaluate_solution


@dataclass(frozen=True)
class ExactResult:
    success: bool
    status: int
    message: str
    runtime_seconds: float
    objective: float | None
    lower_bound: float | None
    mip_gap: float | None
    mip_node_count: int | None
    selected_sets: tuple[int, ...]
    covered_scenario_count: int | None
    feasible: bool | None


def _heuristic_mip_start(instance: Instance) -> np.ndarray:
    """Build a complete feasible MIP start from the better primal-dual result."""
    candidates = (run_cui_consistent(instance), run_reset(instance))
    best = min(candidates, key=lambda result: result.objective)
    checked = evaluate_solution(instance, best.selected_sets)
    if not checked["feasible"]:
        raise RuntimeError("heuristic MIP start is not feasible")

    selected_mask = np.zeros(instance.m, dtype=bool)
    selected_mask[list(best.selected_sets)] = True
    covered_elements = np.zeros(instance.n, dtype=bool)
    for set_index in best.selected_sets:
        covered_elements[list(instance.sets[set_index])] = True
    covered_scenarios = np.asarray(
        [all(covered_elements[element] for element in scenario) for scenario in instance.scenarios],
        dtype=bool,
    )
    start = np.concatenate(
        (
            selected_mask.astype(float),
            covered_elements.astype(float),
            (~covered_scenarios).astype(float),
        )
    )
    expected = float(checked["objective"])
    start_objective = float(
        np.dot(instance.costs, start[: instance.m])
        + np.dot(instance.penalties, start[instance.m + instance.n :])
    )
    if not np.isclose(start_objective, expected, rtol=1e-10, atol=1e-8):
        raise RuntimeError("MIP-start objective does not match independently checked objective")
    return start


def solve_exact(instance: Instance, time_limit_seconds: float) -> ExactResult:
    """Solve the compact binary PC-PSSC formulation with HiGHS and a MIP start."""
    instance.validate()
    m, n, r = instance.m, instance.n, instance.r
    variable_count = m + n + r
    x_offset = 0
    lambda_offset = m
    z_offset = m + n

    objective = np.zeros(variable_count, dtype=float)
    objective[x_offset : x_offset + m] = instance.costs
    objective[z_offset : z_offset + r] = instance.penalties

    row_count = n + r + 1
    matrix = lil_matrix((row_count, variable_count), dtype=float)
    lower = np.full(row_count, -np.inf, dtype=float)
    upper = np.full(row_count, np.inf, dtype=float)

    element_to_sets: list[list[int]] = [[] for _ in range(n)]
    for set_index, candidate in enumerate(instance.sets):
        for element in candidate:
            element_to_sets[element].append(set_index)
    for element in range(n):
        row = element
        for set_index in element_to_sets[element]:
            matrix[row, x_offset + set_index] = 1.0
        matrix[row, lambda_offset + element] = -1.0
        lower[row] = 0.0

    for scenario_index, scenario in enumerate(instance.scenarios):
        row = n + scenario_index
        for element in scenario:
            matrix[row, lambda_offset + element] = 1.0
        matrix[row, z_offset + scenario_index] = float(len(scenario))
        lower[row] = float(len(scenario))

    cardinality_row = n + r
    for scenario_index in range(r):
        matrix[cardinality_row, z_offset + scenario_index] = 1.0
    upper[cardinality_row] = float(r - instance.k)

    csr = matrix.tocsr()
    column_indices = np.arange(variable_count, dtype=np.int32)
    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    highs.setOptionValue("time_limit", float(time_limit_seconds))
    highs.setOptionValue("threads", 1)
    highs.setOptionValue("mip_rel_gap", 0.0)
    highs.addVars(
        variable_count,
        np.zeros(variable_count, dtype=float),
        np.ones(variable_count, dtype=float),
    )
    highs.changeColsCost(variable_count, column_indices, objective)
    highs.changeColsIntegrality(
        variable_count,
        column_indices,
        np.ones(variable_count, dtype=np.uint8),
    )
    highs.addRows(
        row_count,
        lower,
        upper,
        int(csr.nnz),
        csr.indptr.astype(np.int32, copy=False),
        csr.indices.astype(np.int32, copy=False),
        csr.data,
    )
    mip_start = _heuristic_mip_start(instance)
    start_status = highs.setSolution(variable_count, column_indices, mip_start)
    if start_status != highspy.HighsStatus.kOk:
        raise RuntimeError(f"HiGHS rejected MIP start: {start_status}")

    started = perf_counter()
    highs.run()
    runtime = perf_counter() - started
    model_status = highs.getModelStatus()
    solution = highs.getSolution()
    info = highs.getInfo()

    selected: tuple[int, ...] = ()
    covered_count = None
    feasible = None
    objective_value = None
    if solution.value_valid:
        values = np.asarray(solution.col_value, dtype=float)
        selected = tuple(int(i) for i in np.flatnonzero(values[:m] >= 0.5))
        checked = evaluate_solution(instance, selected)
        covered_count = int(checked["covered_scenario_count"])
        feasible = bool(checked["feasible"])
        objective_value = float(checked["objective"])

    status_map = {
        highspy.HighsModelStatus.kOptimal: 0,
        highspy.HighsModelStatus.kTimeLimit: 1,
        highspy.HighsModelStatus.kInfeasible: 2,
        highspy.HighsModelStatus.kUnbounded: 3,
        highspy.HighsModelStatus.kUnboundedOrInfeasible: 4,
    }
    status = status_map.get(model_status, 4)
    lower_bound = info.mip_dual_bound if info.valid else None
    gap = info.mip_gap if info.valid else None
    node_count = info.mip_node_count if info.valid else None
    return ExactResult(
        success=model_status == highspy.HighsModelStatus.kOptimal,
        status=status,
        message=highs.modelStatusToString(model_status),
        runtime_seconds=runtime,
        objective=objective_value,
        lower_bound=float(lower_bound) if lower_bound is not None else None,
        mip_gap=float(gap) if gap is not None else None,
        mip_node_count=int(node_count) if node_count is not None else None,
        selected_sets=selected,
        covered_scenario_count=covered_count,
        feasible=feasible,
    )
