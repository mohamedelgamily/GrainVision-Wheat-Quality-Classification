"""Rebase a detached MLflow snapshot to the sibling artifacts directory."""
import argparse
import sqlite3
from pathlib import Path

def restore(root):
    db=root/"tracking.sqlite"
    artifacts=(root/"artifacts").resolve()
    if not db.is_file() or not artifacts.is_dir():raise FileNotFoundError("Expected tracking.sqlite and artifacts")
    with sqlite3.connect(db) as c:
        runs=c.execute("select run_uuid from runs").fetchall()
        for (rid,) in runs:
            local=artifacts/rid/"artifacts"
            if not (local/"model/MLmodel").is_file():raise ValueError(f"Missing logged model {rid}")
            c.execute("update runs set artifact_uri=? where run_uuid=?",(local.as_uri(),rid))
        c.execute("update experiments set artifact_location=? where experiment_id=1",(artifacts.as_uri(),))
        c.execute("update experiments set artifact_location=? where experiment_id=0",((root/"default").resolve().as_uri(),))
        for name,version,rid in c.execute("select name,version,run_id from model_versions").fetchall():
            uri=(artifacts/rid/"artifacts/model").as_uri()
            c.execute("update model_versions set source=?, storage_location=? where name=? and version=?",(uri,uri,name,version))
        if c.execute("pragma integrity_check").fetchone()!=("ok",):raise ValueError("Invalid registry snapshot")
    print(f"Restored {len(runs)} original run identities at {root}")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);restore(p.parse_args().directory)
