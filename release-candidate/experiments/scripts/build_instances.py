from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pcpssc.design import orlib_design, synthetic_design, validate_design
from pcpssc.generator import SyntheticConfig, generate_synthetic
from pcpssc.orlib import derive_pcpssc_instance, load_orlib_set_cover


def _save_instance(instance, destination: Path, resume: bool) -> dict[str, Any]:
    encoded = json.dumps(
        instance.to_payload(), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    expected_digest = hashlib.sha256(encoded).hexdigest()
    if destination.exists():
        if not resume:
            raise FileExistsError(f"refusing to overwrite frozen instance: {destination}")
        from pcpssc.model import Instance

        existing = Instance.load(destination)
        existing_encoded = json.dumps(
            existing.to_payload(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        existing_digest = hashlib.sha256(existing_encoded).hexdigest()
        if existing_digest != expected_digest:
            raise RuntimeError(f"existing instance differs from regenerated instance: {destination}")
    else:
        written_digest = instance.save(destination)
        if written_digest != expected_digest:
            raise AssertionError("instance digest changed during serialization")
    return {
        "instance_id": instance.instance_id,
        "source": instance.source,
        "path": str(destination),
        "sha256": expected_digest,
        **instance.structural_metrics(),
        "metadata": instance.metadata,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    counts = validate_design()
    manifest: list[dict[str, Any]] = []

    for row in synthetic_design():
        instance = generate_synthetic(
            SyntheticConfig(
                n=row["n"],
                m_over_n=row["m_over_n"],
                r_over_n=row["r_over_n"],
                set_density=row["set_density"],
                scenario_size=row["scenario_size"],
                scenario_overlap=row["scenario_overlap"],
                coverage_fraction=row["coverage_fraction"],
                penalty_scale=row["penalty_scale"],
                cost_model=row["cost_model"],
                seed=row["seed"],
            )
        )
        destination = args.data_root / "instances" / "synthetic" / f"{instance.instance_id}.json.gz"
        entry = _save_instance(instance, destination, args.resume)
        entry["design_id"] = row["design_id"]
        manifest.append(entry)
        print(f"[{len(manifest)}/{counts['total']}] {instance.instance_id}")

    base_cache = {}
    for row in orlib_design(args.data_root / "public_benchmarks" / "orlib"):
        base_path = row["base_path"]
        if base_path not in base_cache:
            base_cache[base_path] = load_orlib_set_cover(base_path)
        instance = derive_pcpssc_instance(
            base_cache[base_path],
            n=row["n"],
            m_over_n=row["m_over_n"],
            r_over_n=row["r_over_n"],
            scenario_size=row["scenario_size"],
            scenario_overlap=row["scenario_overlap"],
            coverage_fraction=row["coverage_fraction"],
            penalty_scale=row["penalty_scale"],
            seed=row["seed"],
        )
        destination = args.data_root / "instances" / "orlib_derived" / f"{instance.instance_id}.json.gz"
        entry = _save_instance(instance, destination, args.resume)
        entry["design_id"] = row["design_id"]
        manifest.append(entry)
        print(f"[{len(manifest)}/{counts['total']}] {instance.instance_id}")

    manifest.sort(key=lambda row: row["design_id"])
    manifest_path = args.data_root / "instances" / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in manifest:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    csv_path = args.data_root / "instances" / "manifest.csv"
    fields = [
        "design_id", "instance_id", "source", "path", "sha256", "n", "m", "r",
        "k", "f", "F", "F_over_f", "mean_set_size", "mean_scenario_size",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(manifest)
    print(json.dumps({"counts": counts, "manifest": str(manifest_path), "csv": str(csv_path)}, indent=2))


if __name__ == "__main__":
    main()

