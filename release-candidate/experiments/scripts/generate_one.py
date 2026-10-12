from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pcpssc.generator import SyntheticConfig, generate_synthetic


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--m-over-n", type=float, default=2.0)
    parser.add_argument("--r-over-n", type=float, default=1.0)
    parser.add_argument("--set-density", choices=["sparse", "medium", "dense"], default="medium")
    parser.add_argument("--scenario-size", choices=["small", "medium", "large"], default="medium")
    parser.add_argument("--scenario-overlap", type=float, default=0.25)
    parser.add_argument("--coverage-fraction", type=float, default=0.75)
    parser.add_argument("--penalty-scale", type=float, default=1.0)
    parser.add_argument("--cost-model", choices=["independent", "size_correlated"], default="independent")
    parser.add_argument("--seed", type=int, default=20260911)
    args = parser.parse_args()

    instance = generate_synthetic(
        SyntheticConfig(
            n=args.n,
            m_over_n=args.m_over_n,
            r_over_n=args.r_over_n,
            set_density=args.set_density,
            scenario_size=args.scenario_size,
            scenario_overlap=args.scenario_overlap,
            coverage_fraction=args.coverage_fraction,
            penalty_scale=args.penalty_scale,
            cost_model=args.cost_model,
            seed=args.seed,
        )
    )
    destination = args.output_root / "instances" / "synthetic" / f"{instance.instance_id}.json.gz"
    digest = instance.save(destination)
    print(json.dumps({"path": str(destination), "sha256": digest, **instance.structural_metrics()}, indent=2))


if __name__ == "__main__":
    main()

