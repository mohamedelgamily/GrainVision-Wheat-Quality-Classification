"""Rebase a detached validation-only MLflow file store."""

import argparse
from hashlib import sha256
from pathlib import Path

import yaml


def rewrite(path, field, destination):
    contents = yaml.safe_load(path.read_text())
    contents[field] = destination.resolve().as_uri()
    staged = path.with_suffix(".tmp")
    staged.write_text(yaml.safe_dump(contents, sort_keys=False))
    staged.replace(path)


def restore(store):
    experiments = sorted(store.glob("*/meta.yaml"))
    if not experiments:
        raise FileNotFoundError(f"No MLflow file-store experiments at {store}")
    for meta in experiments:
        rewrite(meta, "artifact_location", meta.parent)
        for run in meta.parent.glob("*/meta.yaml"):
            artifact_dir = run.parent / "artifacts"
            expected = yaml.safe_load((artifact_dir / "summary.json").read_text())["checkpoint_sha256"]
            actual = sha256((artifact_dir / "model.pt").read_bytes()).hexdigest()
            if expected != actual:
                raise ValueError(f"Follow-up checkpoint hash mismatch for {run.parent.name}")
            rewrite(run, "artifact_uri", artifact_dir)
    print(f"Restored follow-up experiment paths at {store}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    restore(parser.parse_args().directory)
