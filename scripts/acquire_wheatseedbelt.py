"""Reproduce a bounded, packet-aware draw from WheatSeedBelt's labeled archive."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import struct
import time
import urllib.request
import zipfile

SOURCE = "https://binfo.usask.ca/Projects/WheatSeedBelt/WHEATSEEDBELT.zip"
SIZE = 28_685_195_665
ETAG = '"64d6accc-6adc55991"'
INDEX_BYTES = 10_000_000
SEED = 42
CAP = 12
PARTITIONS = {"Train": "train", "Valid": "validation", "Test": "test"}
LABELS = {"0": "FDK", "1": "Unhealthy", "2": "Healthy"}


def fetch(start, count):
    stop = start + count - 1
    range_value = f"bytes={start}-{stop}"
    for attempt in range(3):
        try:
            request = urllib.request.Request(
                SOURCE, headers={"Range": range_value, "If-Match": ETAG},
            )
            with urllib.request.urlopen(request, timeout=80) as response:
                expected = f"bytes {start}-{stop}/{SIZE}"
                if response.headers.get("Content-Range") != expected or response.headers.get("ETag") != ETAG:
                    raise ValueError("The upstream archive identity or byte range changed")
                payload = response.read(count + 1)
            if len(payload) != count:
                raise OSError(f"Incomplete response for {range_value}")
            return payload
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


class ArchiveTail(io.BytesIO):
    """Expose ZIP central directory offsets without allocating the full archive."""
    base = SIZE - INDEX_BYTES

    def seek(self, offset, whence=0):
        relative = offset - self.base if whence == 0 else offset
        return super().seek(relative, whence) + self.base

    def tell(self):
        return super().tell() + self.base


def decode_member(info, payload):
    import zlib

    signature, _, _, method, _, _, _, _, _, name_len, extra_len = struct.unpack(
        "<4s5H3L2H", payload[:30]
    )
    if signature != b"PK\x03\x04" or payload[30:30 + name_len].decode() != info.filename:
        raise ValueError(f"ZIP entry mismatch for {info.filename}")
    start = 30 + name_len + extra_len
    packed = payload[start:start + info.compress_size]
    if method not in (0, 8) or method != info.compress_type:
        raise ValueError(f"Unsupported compression for {info.filename}")
    raw = zlib.decompress(packed, -15) if method == 8 else packed
    if zlib.crc32(raw) != info.CRC or len(raw) != info.file_size:
        raise ValueError(f"ZIP integrity check failed for {info.filename}")
    return raw


def select_samples(infos, prefix, cap=CAP):
    """Preserve the official test set and remove overlapping accession prefixes upstream."""
    metadata = []
    release_paths = set()
    for source_split, split in PARTITIONS.items():
        info = infos[source_split + ".csv"]
        raw = decode_member(info, prefix[info.header_offset:])
        for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
            archive_path = row["Image"]
            label = LABELS[row["Label"]]
            if archive_path in release_paths or archive_path not in infos:
                raise ValueError(f"Duplicate or missing image {archive_path}")
            if PurePosixPath(archive_path).parts[:2] != (source_split, label):
                raise ValueError(f"Annotation and archive disagree for {archive_path}")
            release_paths.add(archive_path)
            packet = row["PackageID"]
            belt, packet_name = packet.split("&", 1)
            accession = re.fullmatch(r"(\d+)-[A-Z]", packet_name)
            if belt == "belt1" and not accession:
                raise ValueError(f"Unrecognized packet format {packet}")
            metadata.append({
                "sample_id": row["ImageID"],
                "member": archive_path,
                "packet": packet,
                "group": accession[1] if accession else packet,
                "split": split,
                "label": label,
                "belt": belt,
            })
    if release_paths != {name for name in infos if name.endswith(".npy")}:
        raise ValueError("Unlisted images in the labeled release")
    if len({row["sample_id"] for row in metadata}) != len(metadata):
        raise ValueError("Duplicate image ID in labeled release")

    test_groups = {r["group"] for r in metadata if r["split"] == "test"}
    validation_groups = {r["group"] for r in metadata if r["split"] == "validation"}
    strata = defaultdict(list)
    excluded = Counter()
    for row in metadata:
        group, split = row["group"], row["split"]
        if row["belt"] != "belt1":
            excluded["different_belt"] += 1
        elif (split != "test" and group in test_groups) or (
            split == "train" and group in validation_groups
        ):
            excluded["shared_accession_prefix"] += 1
        else:
            strata[(split, row["packet"], row["label"])].append(row)

    def rank(row):
        return hashlib.sha256(f"{SEED}:{row['sample_id']}".encode()).digest()

    selected = [row for key in sorted(strata) for row in sorted(strata[key], key=rank)[:cap]]
    return metadata, selected, excluded


def acquire_image(row, info, target):
    import numpy as np
    from PIL import Image

    name = hashlib.sha256(row["sample_id"].encode()).hexdigest()[:24]
    image_file = target / (name + ".png")
    receipt = target / (name + ".json")
    if receipt.is_file() and image_file.is_file():
        recorded = json.loads(receipt.read_text())
        if recorded["member"] == info.filename and recorded["png_sha256"] == hashlib.sha256(
            image_file.read_bytes()
        ).hexdigest():
            return
    data = fetch(info.header_offset, 30 + len(info.filename.encode()) + 1024 + info.compress_size)
    raw = decode_member(info, data)
    pixels = np.load(io.BytesIO(raw), allow_pickle=False)
    if pixels.dtype != np.uint8 or pixels.shape != (1500, 2200, 3):
        raise ValueError(f"Unexpected image schema {pixels.dtype} {pixels.shape}: {info.filename}")
    image = Image.fromarray(pixels).resize((550, 375), Image.Resampling.LANCZOS)
    temporary_image = target / (name + f".{os.getpid()}.png")
    temporary_receipt = target / (name + f".{os.getpid()}.receipt")
    image.save(temporary_image)
    temporary_image.replace(image_file)
    temporary_receipt.write_text(json.dumps({
        **row,
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "png_sha256": hashlib.sha256(image_file.read_bytes()).hexdigest(),
        "archive_crc32": f"{info.CRC:08x}",
        "image": image_file.name,
    }, indent=2) + "\n")
    temporary_receipt.replace(receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".v2/data"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--reverse", action="store_true", help="Process the other end of the same frozen plan first")
    parser.add_argument("--index", type=int, action="append", help="Retry a selected zero-based sample index")
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    index = args.data / "wheatseedbelt-tail.bin"
    prefix = args.data / "wheatseedbelt-csv-range.bin"
    if not index.exists():
        index.write_bytes(fetch(SIZE - INDEX_BYTES, INDEX_BYTES))
    if not prefix.exists():
        prefix.write_bytes(fetch(0, 32_768))
    with zipfile.ZipFile(ArchiveTail(index.read_bytes())) as archive:
        infos = {info.filename: info for info in archive.infolist() if not info.is_dir()}
    metadata, selected, excluded = select_samples(infos, prefix.read_bytes())
    group_sets = {name: {r["group"] for r in selected if r["split"] == name} for name in PARTITIONS.values()}
    if sum(map(len, group_sets.values())) != len(set.union(*group_sets.values())):
        raise ValueError("Accession prefix leakage after selection")
    plan = args.data / "wheatseedbelt-selection.json"
    planned = json.dumps(selected, indent=2) + "\n"
    if plan.exists() and plan.read_text() != planned:
        raise ValueError("A different selection has already been frozen")
    plan.write_text(planned)
    summary = {
        "official_total": len(metadata),
        "official_counts": {name: Counter(r["label"] for r in metadata if r["split"] == name) for name in group_sets},
        "excluded": excluded,
        "planned_total": len(selected),
        "planned_counts": {name: Counter(r["label"] for r in selected if r["split"] == name) for name in group_sets},
        "planned_groups": {name: sorted(values) for name, values in group_sets.items()},
        "planned_bytes": sum(infos[r["member"]].compress_size for r in selected),
        "plan_sha256": hashlib.sha256(planned.encode()).hexdigest(),
        "release_index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
    }
    (args.data / "wheatseedbelt-selection-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if args.download:
        target = args.data / "wheatseedbelt"
        target.mkdir(exist_ok=True)
        queue = [selected[index] for index in args.index] if args.index else selected
        if args.reverse:
            queue = list(reversed(queue))
        failures = []
        completed = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(acquire_image, row, infos[row["member"]], target): row
                    for row in queue}
            for job in as_completed(jobs):
                try:
                    job.result()
                except (OSError, ValueError) as error:
                    row = jobs[job]
                    failures.append(row["sample_id"])
                    print(f"Failed {row['sample_id']}: {error}", flush=True)
                    continue
                completed += 1
                if completed == 1 or completed % 25 == 0 or completed == len(queue):
                    print(f"Verified {completed}/{len(queue)} scheduled image records", flush=True)
        if failures:
            raise SystemExit(f"{len(failures)} acquisition failures. Retry without changing the frozen plan")



if __name__ == "__main__":
    main()
