"""Recompute reported WheatSeedBelt benchmark results from saved artifacts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from src.v2.expanded_experiment import CLASSES, digest, metric_summary, packet_intervals

EXPECTED_ROLES = ("champion", "challenger")
SOURCE_FIELDS = ("sample_id", "member", "packet", "group", "split", "label", "belt")
FROZEN_SOURCES = (
    Path("src/v2/expanded_experiment.py"),
    Path("src/v2/expanded_features.py"),
    Path("src/v2/features.py"),
    Path("scripts/acquire_expanded_wheatseedbelt.py"),
)


def load(path):
    return json.loads(path.read_text())


def verify(root):
    frozen = load(root / "frozen_selection.json")
    results = load(root / "final_results.json")
    recorded_sources = {}
    for original, checksum in frozen["code_sha256"].items():
        parts = Path(original).parts
        matches = [path for path in FROZEN_SOURCES if parts[-len(path.parts):] == path.parts]
        if len(matches) != 1 or matches[0] in recorded_sources:
            raise ValueError(f"Unexpected frozen source: {original}")
        recorded_sources[matches[0]] = checksum
    if set(recorded_sources) != set(FROZEN_SOURCES):
        raise ValueError("Incomplete frozen source manifest")
    for path, checksum in recorded_sources.items():
        if digest(path) != checksum:
            raise ValueError(f"Frozen source digest differs: {path}")
    if digest(root / "preprocessing_freeze.json") != frozen["preprocessing_sha256"]:
        raise ValueError("Segmentation settings no longer match the frozen source")
    runs = pd.read_csv(root / "mlflow_runs.csv").set_index("run_id")
    if runs.index.has_duplicates:
        raise ValueError("The experiment export contains duplicate run IDs")
    source = pd.read_csv(root / "test_manifest.csv", dtype={"group": str})
    accepted = source[source.accepted].set_index("sample_id")
    if accepted.index.has_duplicates or set(accepted.label) != set(CLASSES):
        raise ValueError("Unsound accepted benchmark manifest")
    old = pd.read_csv(root / "development_manifest.csv", dtype={"group": str})
    if set(old.group) & set(source.group) or set(old.raw_sha256) & set(source.raw_sha256):
        raise ValueError("Manifests share groups or exact captures")
    if len(accepted) != results["retained_test"] or len(source) != results["eligible_test"]:
        raise ValueError("Report counts differ from the accepted and eligible manifests")
    if old.sample_id.duplicated().any() or source.sample_id.duplicated().any():
        raise ValueError("Repeated sample identity in a saved manifest")
    if digest(root / "cv_fold_manifest.json") != frozen["fold_sha256"]:
        raise ValueError("Grouped fold assignments no longer match model selection")
    plan_path = root / "acquisition_plan.json"
    if plan_path.is_file():
        if digest(plan_path) != frozen["plan_sha256"]:
            raise ValueError("Acquisition plan no longer matches model selection")
        acquired = pd.concat([old, source], ignore_index=True)
        expected = pd.DataFrame(load(plan_path))[list(SOURCE_FIELDS)].astype(str).sort_values("sample_id")
        observed = acquired[list(SOURCE_FIELDS)].astype(str).sort_values("sample_id")
        if not expected.reset_index(drop=True).equals(observed.reset_index(drop=True)):
            raise ValueError("Saved capture identities or annotations differ from the acquisition plan")
    prior = set((root / "previously_scored_ids.txt").read_text().splitlines())
    if len(prior) != 423 or len(prior & set(accepted.index)) != results["prior_scored_accepted"]:
        raise ValueError("Prior benchmark exposure counts differ from the frozen inventory")
    predictions = {}
    for role in EXPECTED_ROLES:
        file = root / f"{role}_predictions.csv"
        outcome = results[role]
        if digest(file) != outcome["predictions_sha256"] or outcome["family"] != frozen[role]["family"]:
            raise ValueError(f"Frozen predictions or model family differ for {role}")
        data = pd.read_csv(file, dtype={"group": str}).set_index("sample_id")
        if set(data.index) != set(accepted.index) or data.index.has_duplicates:
            raise ValueError(f"Wrong benchmark population for {role}")
        labels = accepted.loc[data.index]
        if not data.actual.equals(labels.label) or not data.group.equals(labels.group):
            raise ValueError(f"Saved labels or groups differ from source metadata for {role}")
        if not np.array_equal(data.previously_scored_image, data.index.isin(prior)):
            raise ValueError(f"Prior exposure flags differ for {role}")
        probabilities = data[CLASSES].to_numpy()
        if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                or not np.allclose(probabilities.sum(axis=1), 1)
                or not np.array_equal(np.asarray(CLASSES)[probabilities.argmax(axis=1)], data.predicted)):
            raise ValueError(f"Invalid serialized predictions for {role}")
        measures = metric_summary(data.actual, probabilities)
        if any(not np.isclose(value, outcome[key]) for key, value in measures.items()):
            raise ValueError(f"Recorded metrics differ from saved predictions for {role}")
        log = runs.loc[outcome["run_id"]]
        if any(not np.isclose(value, float(log[f"metrics.{key}"])) for key, value in measures.items()):
            raise ValueError(f"MLflow metrics disagree for {role}")
        if confusion_matrix(data.actual, data.predicted, labels=CLASSES).tolist() != outcome["confusion"]:
            raise ValueError(f"The recorded confusion matrix differs for {role}")
        details = classification_report(data.actual, data.predicted, labels=CLASSES,
                                        output_dict=True, zero_division=0)
        for label, line in details.items():
            if isinstance(line, dict):
                if any(not np.isclose(v, outcome["classification_report"][label][k]) for k,v in line.items()):
                    raise ValueError(f"Per-class metrics differ for {role}: {label}")
            elif not np.isclose(line, outcome["classification_report"][label]):
                raise ValueError(f"Overall class report differs for {role}: {label}")
        observed_groups = {g: {"n": len(part), "accuracy": float((part.actual == part.predicted).mean())}
                           for g, part in data.groupby("group")}
        if observed_groups != outcome["per_group"]:
            raise ValueError(f"Packet-level evaluation differs for {role}")
        predictions[role] = data.reset_index()
    fresh = packet_intervals(predictions)
    recorded = results["paired_bootstrap"]
    if not np.allclose(fresh["challenger_minus_champion_macro_f1"], recorded["challenger_minus_champion_macro_f1"]):
        raise ValueError("Recorded paired interval differs")
    for role in EXPECTED_ROLES:
        for metric in ("accuracy", "macro_f1"):
            if not np.allclose(fresh["per_role"][role][metric], recorded["per_role"][role][metric]):
                raise ValueError(f"Recorded {metric} interval differs for {role}")
    explanation = load(root / "shap_checks.json")
    if explanation["maximum_additivity_error"] > 1e-5:
        raise ValueError("Saved explanation fails probability additivity")
    return {"verified_test_ids": len(accepted), "groups": accepted.group.nunique(),
            "bootstrap_replicates": fresh["replicates"], "verified_roles": list(EXPECTED_ROLES)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("artifacts/expanded"))
    print(json.dumps(verify(parser.parse_args().evidence), indent=2))
