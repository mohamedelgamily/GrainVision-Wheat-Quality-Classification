"""Check the checksums of all shipped publication files."""
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "SHA256SUMS.json").read_text())
    for name, expected in manifest.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid publication inventory path: {name}")
        path = ROOT / relative
        if not path.is_file() or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"Missing or nonlocal publication file: {name}")
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Publication checksum mismatch: {name}")
    print(f"Verified {len(manifest)} publication checksums")


if __name__ == "__main__":
    main()
