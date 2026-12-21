"""Bundle and restore a relocatable SQLite MLflow store with fitted models."""
import argparse
import json
from pathlib import Path
import shutil
import sqlite3

import mlflow
import numpy as np
import pandas as pd

from src.v2.expanded_experiment import CLASSES, REGISTRY, ROOT, digest, tracker
from src.v2.expanded_features import ART


def export(target):
    if target.exists():
        raise FileExistsError(target)
    source = ROOT / "runtime"
    tracker()
    target.mkdir(parents=True)
    location = (source / "mlflow" / "artifacts").resolve()
    shutil.copytree(location, target / "artifacts")
    shutil.copytree(source / "models", target / "models")
    with sqlite3.connect(f"file:{(source / 'mlflow' / 'tracking.sqlite').resolve()}?mode=ro", uri=True) as db:
        with sqlite3.connect(target / "tracking.sqlite") as copied:
            db.backup(copied)
            nested = copied.execute("select experiment_id, artifact_location from experiments where name = ?",
                                    ("WheatSeedBelt — Nested Grouped Evaluation",)).fetchone()
            if nested and Path(nested[1]).is_absolute():
                experiment_id, old = nested
                source = Path(old).resolve()
                if source != (Path("mlruns") / str(experiment_id)).resolve():
                    raise ValueError("Unexpected nested experiment artifact path")
                shutil.copytree(source, target / "artifacts" / "nested")
                portable = location.as_uri() + "/nested"
                copied.execute("update experiments set artifact_location = ? where experiment_id = ?",
                               (portable, experiment_id))
                for prefix in (source.as_uri(), str(source)):
                    copied.execute("update runs set artifact_uri = ? || substr(artifact_uri, ?) "
                                   "where experiment_id = ? and artifact_uri like ?",
                                   (portable, len(prefix) + 1, experiment_id, prefix + "/%"))
    frozen = json.loads((ART / "frozen_selection.json").read_text())
    final = json.loads((ART / "final_results.json").read_text())
    columns = frozen["features"]
    fixture = pd.DataFrame(np.linspace(.15, 1.3, len(columns) * 3).reshape(3, -1), columns=columns)
    roles = {}
    client = mlflow.MlflowClient()
    for role in ("champion", "challenger"):
        alias = client.get_model_version_by_alias(REGISTRY, role)
        loaded = mlflow.sklearn.load_model(f"models:/{REGISTRY}@{role}")
        roles[role] = {"version": str(alias.version), "run_id": alias.run_id,
                       "local_model_sha256": digest(target / "models" / f"{role}.joblib"),
                       "synthetic_probabilities": loaded.predict_proba(fixture).tolist()}
        if alias.run_id != final[role]["run_id"]:
            raise ValueError(f"Registry lineage differs for {role}")
    manifest = {"old_artifact_uri": location.as_uri(), "registry": REGISTRY, "roles": roles,
                "sqlite_sha256": digest(target / "tracking.sqlite"), "columns": columns,
                "fixture": fixture.to_numpy().tolist(), "class_order": CLASSES}
    (target / "runtime_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def restore(source, target):
    if target.exists():
        raise FileExistsError(target)
    manifest = json.loads((source / "runtime_manifest.json").read_text())
    if digest(source / "tracking.sqlite") != manifest["sqlite_sha256"]:
        raise ValueError("SQLite archive checksum differs")
    for name, role in manifest["roles"].items():
        if digest(source / "models" / f"{name}.joblib") != role["local_model_sha256"]:
            raise ValueError(f"Fitted {name} checksum differs")
    shutil.copytree(source, target)
    old = manifest["old_artifact_uri"]
    new = (target / "artifacts").resolve().as_uri()
    db = (target / "tracking.sqlite").resolve()
    with sqlite3.connect(db) as connection:
        for table, columns in {
            "experiments": ("artifact_location",),
            "runs": ("artifact_uri",),
            "model_versions": ("source", "storage_location"),
        }.items():
            present = {r[1] for r in connection.execute(f"pragma table_info({table})")}
            for column in columns:
                if column in present:
                    connection.execute(f"update {table} set {column} = ? || substr({column}, ?) "
                                       f"where {column} like ?", (new, len(old) + 1, old + "%"))
        if connection.execute("pragma integrity_check").fetchone()[0] != "ok":
            raise ValueError("Relocated SQLite integrity check failed")
    mlflow.set_tracking_uri(f"sqlite:///{db}")
    mlflow.set_registry_uri(f"sqlite:///{db}")
    client = mlflow.MlflowClient()
    values = pd.DataFrame(manifest["fixture"], columns=manifest["columns"])
    for role, meta in manifest["roles"].items():
        alias = client.get_model_version_by_alias(manifest["registry"], role)
        if alias.run_id != meta["run_id"] or str(alias.version) != meta["version"]:
            raise ValueError(f"Restored {role} lineage differs")
        for path in (f"{manifest['registry']}@{role}", f"{manifest['registry']}/{meta['version']}"):
            model = mlflow.sklearn.load_model(f"models:/{path}")
            if not np.allclose(model.predict_proba(values), meta["synthetic_probabilities"]):
                raise ValueError(f"Restored inference failed for {path}")
    print("Restored both aliases and numbered versions and verified inference on a synthetic portability fixture.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "restore"])
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", nargs="?", type=Path)
    args = parser.parse_args()
    if args.action == "export":
        export(args.source)
    elif args.destination is not None:
        restore(args.source, args.destination)
    else:
        parser.error("restore requires source and destination")
