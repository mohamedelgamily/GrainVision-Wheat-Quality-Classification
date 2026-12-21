"""Save the verified acquisition plan and completed-record counts without source pixels."""
from collections import Counter
from hashlib import sha256
import json
import shutil

from scripts.acquire_expanded_wheatseedbelt import BASE, REFERENCE
from src.v2.expanded_features import ART, verified_rows


def main():
    source = BASE / "plan.json"
    summary = json.loads((BASE / "acquisition_summary.json").read_text())
    if sha256(source.read_bytes()).hexdigest() != summary["plan_sha256"]:
        raise ValueError("Acquisition plan and source summary differ")
    receipts = verified_rows(BASE, "development") + verified_rows(BASE, "test")
    if len(receipts) != summary["eligible"]:
        raise ValueError("The acquired records do not cover the declared population")
    if len({row["raw_sha256"] for row, _ in receipts}) != len(receipts):
        raise ValueError("The completed acquisition contains repeated source captures")
    reused = 0
    for row, image in receipts:
        previous = REFERENCE / "wheatseedbelt" / image.with_suffix(".json").name
        if previous.is_file():
            original = json.loads(previous.read_text())
            if all(original.get(name) == row[name] for name in ("sample_id", "raw_sha256", "png_sha256", "archive_crc32")):
                reused += 1
    summary["last_transfer_preflight"] = {
        key: summary.pop(key) for key in ("previous_captures_reusable", "already_acquired", "missing",
                                         "missing_compressed_bytes", "free_disk_bytes", "available_ram_bytes",
                                         "worker_ram_budget_bytes", "estimated_retained_cache_bytes")
    }
    summary["completed"] = {
        "verified": len(receipts),
        "matching_preserved_receipts": reused,
        "additional_verified": len(receipts) - reused,
        "by_publisher_split": dict(Counter(row["split"] for row, _ in receipts)),
    }
    shutil.copyfile(source, ART / "acquisition_plan.json")
    (ART / "acquisition_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
