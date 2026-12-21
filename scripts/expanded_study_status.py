"""Check the frozen acquisition by publisher cohort without reading test pixels."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(".v2/expanded-study")


def status(root=ROOT):
    plan = json.loads((root / "plan.json").read_text())
    eligible, received = Counter(), Counter()
    for row in plan:
        cohort = "benchmark" if row["split"] == "test" else "development"
        eligible[cohort] += 1
        name = sha256(row["sample_id"].encode()).hexdigest()[:24] + ".json"
        if (root / "images" / name).is_file():
            received[cohort] += 1
    return {key: {"eligible": eligible[key], "received": received[key]}
            for key in ("development", "benchmark")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require", choices=["development", "benchmark", "all"])
    args = parser.parse_args()
    checks = status()
    print(json.dumps(checks, indent=2))
    if args.require:
        checked = checks.values() if args.require == "all" else [checks[args.require]]
        if any(r["received"] != r["eligible"] for r in checked):
            raise SystemExit(1)
