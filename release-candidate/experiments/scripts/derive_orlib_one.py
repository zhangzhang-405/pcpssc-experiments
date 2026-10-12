from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pcpssc.orlib import derive_pcpssc_instance, load_orlib_set_cover


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--m-over-n", type=float, default=2.0)
    parser.add_argument("--r-over-n", type=float, default=1.0)
    parser.add_argument("--scenario-size", choices=["small", "medium", "large"], default="medium")
    parser.add_argument("--scenario-overlap", type=float, default=0.25)
    parser.add_argument("--coverage-fraction", type=float, default=0.75)
    parser.add_argument("--penalty-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260911)
    args = parser.parse_args()

    base = load_orlib_set_cover(args.base)
    instance = derive_pcpssc_instance(
        base,
        n=args.n,
        m_over_n=args.m_over_n,
        r_over_n=args.r_over_n,
        scenario_size=args.scenario_size,
        scenario_overlap=args.scenario_overlap,
        coverage_fraction=args.coverage_fraction,
        penalty_scale=args.penalty_scale,
        seed=args.seed,
    )
    destination = args.output_root / "instances" / "orlib_derived" / f"{instance.instance_id}.json.gz"
    digest = instance.save(destination)
    print(
        json.dumps(
            {
                "base": {
                    "name": base.name,
                    "rows": base.row_count,
                    "columns": base.column_count,
                    "sha256": base.sha256,
                },
                "derived": {
                    "path": str(destination),
                    "sha256": digest,
                    **instance.structural_metrics(),
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

