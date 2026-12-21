"""Recompute Experiment B from saved predictions and check all fold allocations."""
import json

import numpy as np
import pandas as pd

from scripts.verify_expanded_evidence import verify as verify_holdout
from src.v2.nested_study import ART, CLASSES, OUT, digest, partition, summarize


def check():
    plan = json.loads((OUT/"split_manifest.json").read_text())
    scope = json.loads((OUT/"dataset_scope.json").read_text())
    comparison = json.loads((OUT/"comparison.json").read_text())
    source = pd.concat([pd.read_csv(ART/f"{name}_manifest.csv", dtype={"group":str})
                        for name in ("development","test")], ignore_index=True)
    source = source.loc[source.accepted].set_index("sample_id")
    assert not source.index.has_duplicates and source.raw_sha256.is_unique
    population = set(source.group)
    assert len(source) == scope["retained"] == 3311
    assert partition(source) == plan["population"]
    for filename, expected in plan["feature_hashes"].items():
        if (ART / filename).is_file():
            assert digest(ART / filename) == expected, filename
    groups_seen = set()
    lookup = {}
    for fold in plan["folds"]:
        fit, test = (set(fold[key]["groups"]) for key in ("development","evaluation"))
        assert fit | test == population and not (fit & test or groups_seen & test)
        groups_seen.update(test)
        lookup.update(dict.fromkeys(test, fold["fold"]))
        for key, groups in (("development", fit), ("evaluation", test)):
            assert partition(source.loc[source.group.isin(groups)]) == fold[key]
            assert all(fold[key]["classes"].values())
        inner_seen = set()
        for inner in fold["inner"]:
            left, right = (set(inner[k]["groups"]) for k in ("fit","validation"))
            assert left | right == fit and not (test & (left | right) or left & right or right & inner_seen)
            inner_seen.update(right)
            for key, groups in (("fit", left), ("validation",right)):
                assert partition(source.loc[source.group.isin(groups)]) == inner[key]
                assert all(inner[key]["classes"].values())
        assert inner_seen == fit
    assert groups_seen == population
    runs = pd.read_csv(OUT/"mlflow_runs.csv").set_index("run_id")
    for row in comparison["models"]:
        path = OUT / f"{row['family']}_{row['representation']}_oof.csv"
        assert digest(path) == row["prediction_sha256"]
        pred = pd.read_csv(path,dtype={"group":str}).set_index("sample_id")
        assert not pred.index.has_duplicates and set(pred.index) == set(source.index)
        assert pred.actual.equals(source.loc[pred.index].label)
        assert pred.group.equals(source.loc[pred.index].group)
        assert pred.fold.equals(pred.group.map(lookup))
        probs = pred[CLASSES].to_numpy()
        assert np.allclose(probs.sum(axis=1),1) and (probs>=0).all()
        assert (pred.predicted == np.asarray(CLASSES)[probs.argmax(axis=1)]).all()
        computed = summarize(pred)
        assert np.allclose(computed["cluster_95"]["macro_f1"], row["cluster_95"]["macro_f1"])
        assert computed["confusion"] == row["confusion"]
        for key in ("macro_f1","accuracy","weighted_f1","balanced_accuracy","roc_auc_macro_ovr"):
            assert np.isclose(computed[key],row[key]) and np.isclose(computed[key],runs.loc[row["run_id"],f"metrics.{key}"])
        for key in ("macro_f1","accuracy","balanced_accuracy"):
            scores = []
            for fold in row["folds"]:
                observed = summarize(pred.loc[pred.fold==fold["fold"]])
                assert np.isclose(observed[key],fold[key])
                scores.append(observed[key])
            assert np.isclose(np.mean(scores),row[f"outer_mean_{key}"])
            assert np.isclose(np.std(scores,ddof=1),row[f"outer_sd_{key}"])
    return {"holdout": verify_holdout(ART), "nested_ids_per_model": len(source), "groups": len(population),
            "outer_folds": len(plan["folds"]), "nested_configurations": len(comparison["models"]), "nested_runs": len(runs)}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
