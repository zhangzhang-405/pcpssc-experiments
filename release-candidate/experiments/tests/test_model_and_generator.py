from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pcpssc.generator import SyntheticConfig, generate_synthetic
from pcpssc.model import Instance, evaluate_solution


def sample_instance():
    return generate_synthetic(
        SyntheticConfig(
            n=30,
            m_over_n=2.0,
            r_over_n=1.0,
            set_density="medium",
            scenario_size="medium",
            scenario_overlap=0.25,
            coverage_fraction=0.75,
            penalty_scale=1.0,
            cost_model="independent",
            seed=20260911,
        )
    )


def test_generator_is_deterministic():
    first = sample_instance()
    second = sample_instance()
    assert first.to_payload() == second.to_payload()


def test_all_sets_cover_every_scenario():
    instance = sample_instance()
    result = evaluate_solution(instance, range(instance.m))
    assert result["feasible"]
    assert result["covered_scenario_count"] == instance.r
    assert result["penalty_cost"] == 0


def test_round_trip(tmp_path):
    instance = sample_instance()
    path = tmp_path / "instance.json.gz"
    instance.save(path)
    loaded = Instance.load(path)
    assert loaded == instance

