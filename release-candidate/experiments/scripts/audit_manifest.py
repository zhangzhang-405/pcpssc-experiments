from __future__ import annotations

from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pcpssc.model import Instance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line]
    failures = []
    ids = [row["instance_id"] for row in rows]
    paths = [row["path"] for row in rows]
    if len(ids) != len(set(ids)):
        failures.append("duplicate instance_id")
    if len(paths) != len(set(paths)):
        failures.append("duplicate path")

    F_over_f_values = []
    for row in rows:
        path = Path(row["path"])
        if not path.exists():
            failures.append(f"missing file: {path}")
            continue
        instance = Instance.load(path)
        encoded = json.dumps(
            instance.to_payload(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        if digest != row["sha256"]:
            failures.append(f"checksum mismatch: {path}")
        if instance.instance_id != row["instance_id"]:
            failures.append(f"instance id mismatch: {path}")
        F_over_f_values.append(float(row["F_over_f"]))

    counts = Counter((row["source"], int(row["n"])) for row in rows)
    expected = {
        (source, n): expected_count
        for source, expected_count in (("synthetic", 40), ("orlib_derived", 20))
        for n in (30, 60, 90, 120, 150, 180)
    }
    if counts != expected:
        failures.append(f"group counts differ: actual={dict(counts)}")

    formal_paths = {Path(path).resolve() for path in paths}
    instance_root = args.manifest.parent
    unlisted = sorted(
        str(path)
        for path in instance_root.glob("*/*.json.gz")
        if path.resolve() not in formal_paths
    )
    report = {
        "manifest_rows": len(rows),
        "group_counts": {f"{source}:n={n}": count for (source, n), count in sorted(counts.items())},
        "F_over_f_min": min(F_over_f_values),
        "F_over_f_max": max(F_over_f_values),
        "unlisted_pilot_files": unlisted,
        "failure_count": len(failures),
        "failures": failures,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

