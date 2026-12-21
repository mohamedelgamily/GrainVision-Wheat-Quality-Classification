"""Stream every eligible archive member and reuse verified captures."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
import zipfile

import psutil
import requests
from urllib3.exceptions import HTTPError as TransportError

from scripts import acquire_wheatseedbelt as original

BASE = Path(".v2/expanded-study")
REFERENCE = Path(".v2/data")
SESSION = threading.local()
IDENTITY = {"source": original.SOURCE, "archive_bytes": original.SIZE, "etag": original.ETAG}
FIELDS = ("sample_id", "member", "packet", "group", "split", "label", "belt")


def fetch(start, count):
    if not hasattr(SESSION, "http"):
        SESSION.http = requests.Session()
    end = start + count - 1
    expected = f"bytes {start}-{end}/{original.SIZE}"
    headers = {"Range": f"bytes={start}-{end}", "If-Match": original.ETAG}
    for attempt in range(4):
        try:
            with SESSION.http.get(original.SOURCE, headers=headers, timeout=(20, 75), stream=True) as response:
                response.raise_for_status()
                if (response.status_code != 206 or response.headers.get("Content-Range") != expected
                        or response.headers.get("ETag") != original.ETAG):
                    raise ValueError(f"Release identity or byte range mismatch at {start}")
                data = response.raw.read(count + 1)
                if len(data) != count:
                    raise OSError(f"Incomplete byte range at {start}: {len(data)}/{count}")
            return data
        except (requests.RequestException, TransportError, OSError):
            SESSION.http.close()
            SESSION.http = requests.Session()
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def valid_receipt(row, info, directory):
    name = sha256(row["sample_id"].encode()).hexdigest()[:24]
    image = directory / f"{name}.png"
    receipt = directory / f"{name}.json"
    if not receipt.is_file() or not image.is_file():
        return None
    data = json.loads(receipt.read_text())
    if (any(data.get(key) != row[key] for key in FIELDS)
            or data.get("archive_crc32") != f"{info.CRC:08x}"
            or not re.fullmatch(r"[0-9a-f]{64}", data.get("raw_sha256", ""))
            or data.get("image") != image.name
            or sha256(image.read_bytes()).hexdigest() != data.get("png_sha256")):
        raise ValueError(f"Capture identity failed for {row['sample_id']}")
    return image, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--cohort", choices=["development", "benchmark", "all"], default="all")
    options = parser.parse_args()
    root, source = options.root, options.reference
    root.mkdir(parents=True, exist_ok=True)
    target = root / "images"
    target.mkdir(exist_ok=True)
    live_prefix = fetch(0, 4096)
    index = source / "wheatseedbelt-tail.bin"
    prefix = source / "wheatseedbelt-csv-range.bin"
    if not index.exists():
        root_index = root / index.name
        if not root_index.exists():
            root_index.write_bytes(fetch(original.SIZE - original.INDEX_BYTES, original.INDEX_BYTES))
        index = root_index
    if not prefix.exists():
        root_prefix = root / prefix.name
        if not root_prefix.exists():
            root_prefix.write_bytes(fetch(0, 32_768))
        prefix = root_prefix
    annotation_bytes = prefix.read_bytes()
    if annotation_bytes[:4096] != live_prefix:
        raise ValueError("Cached release prefix differs from the current authoritative archive")
    index_bytes = index.read_bytes()
    with zipfile.ZipFile(original.ArchiveTail(index_bytes)) as archive:
        infos = {entry.filename: entry for entry in archive.infolist() if not entry.is_dir()}
    metadata, eligible, excluded = original.select_samples(infos, annotation_bytes, cap=None)
    groups = {split: {r["group"] for r in eligible if r["split"] == split} for split in original.PARTITIONS.values()}
    if sum(map(len, groups.values())) != len(set.union(*groups.values())):
        raise ValueError("A related accession crosses publisher partitions after conservative filtering")
    plan = root / "plan.json"
    encoded = (json.dumps(eligible, indent=2) + "\n").encode()
    if plan.exists() and plan.read_bytes() != encoded:
        raise ValueError("The eligible cohort differs from the frozen acquisition plan")
    plan.write_bytes(encoded)
    reused, existing, missing = [], 0, []
    for row in eligible:
        info = infos[row["member"]]
        if valid_receipt(row, info, target):
            existing += 1
        elif pair := valid_receipt(row, info, source / "wheatseedbelt"):
            reused.append(pair)
        else:
            missing.append(row)
    space = shutil.disk_usage(root)
    memory = psutil.virtual_memory()
    summary = {**IDENTITY, "official_labeled": len(metadata), "eligible": len(eligible),
               "excluded": dict(excluded), "counts": {k: dict(Counter(r["label"] for r in eligible if r["split"] == k))
                                                       for k in groups},
               "groups": {k: sorted(v) for k, v in groups.items()},
               "index_sha256": sha256(index_bytes).hexdigest(),
               "annotation_prefix_sha256": sha256(annotation_bytes).hexdigest(),
               "plan_sha256": sha256(encoded).hexdigest(), "previous_captures_reusable": len(reused),
               "already_acquired": existing, "missing": len(missing),
               "missing_compressed_bytes": sum(infos[r["member"]].compress_size for r in missing),
               "free_disk_bytes": space.free, "available_ram_bytes": memory.available,
               "worker_ram_budget_bytes": options.workers * 45_000_000,
               "estimated_retained_cache_bytes": len(eligible) * 300_000}
    (root / "acquisition_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if not options.download:
        return
    if space.free < summary["estimated_retained_cache_bytes"] + 1_000_000_000:
        raise OSError("Insufficient space to retain verified captures and working evidence")
    if memory.available < summary["worker_ram_budget_bytes"]:
        raise OSError("Worker memory budget exceeds currently available RAM")
    for image, receipt in reused:
        shutil.copyfile(image, target / image.name)
        shutil.copyfile(receipt, target / receipt.name)
    print(f"Reused {len(reused)} verified image/receipt pairs", flush=True)
    if options.cohort != "all":
        missing = [row for row in missing if (row["split"] == "test") == (options.cohort == "benchmark")]
    missing.sort(key=lambda r: (r["split"] == "test", infos[r["member"]].header_offset))
    print(f"Scheduled {len(missing)} missing {options.cohort} captures", flush=True)
    original.fetch = fetch
    failures = []
    start = time.monotonic()
    bytes_done = 0
    done = 0
    with ThreadPoolExecutor(max_workers=options.workers) as pool:
        jobs = {pool.submit(original.acquire_image, row, infos[row["member"]], target): row for row in missing}
        for job in as_completed(jobs):
            row = jobs[job]
            try:
                job.result()
            except Exception as error:
                failures.append(row["sample_id"])
                print(f"Failed {row['sample_id']}: {type(error).__name__}: {error}", flush=True)
                continue
            done += 1
            bytes_done += infos[row["member"]].compress_size
            if done == 1 or done % 25 == 0 or done == len(missing):
                elapsed = time.monotonic() - start
                print(f"Downloaded {done}/{len(missing)} new captures, {bytes_done/elapsed/1e6:.2f} MB/s", flush=True)
    if failures:
        raise SystemExit(f"Retry {len(failures)} missing members using the same plan")
    print(f"Completed scheduled {options.cohort} acquisition", flush=True)


if __name__ == "__main__":
    main()
