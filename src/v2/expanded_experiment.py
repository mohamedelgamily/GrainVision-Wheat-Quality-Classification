"""Nested group selection and subsequent evaluation on the WheatSeedBelt benchmark."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_curve
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .experiment import macro, metric_summary
from .expanded_features import ART, ROOT, SETS
from .features import CLASSES

SEED = 42
TOLERANCE = 0.015
EXPERIMENT = "WheatSeedBelt — Grain Quality and Seed Grading"
REGISTRY = "wheatseedbelt-appearance-expanded"
FAMILIES = {
    "majority": (DummyClassifier(strategy="prior"), {}),
    "logistic": (make_pipeline(StandardScaler(), LogisticRegression(
        class_weight="balanced", max_iter=1500, random_state=SEED)),
        {"logisticregression__C": [0.01, 0.05, 0.2, 1.0]}),
    "forest": (RandomForestClassifier(
        n_estimators=150, class_weight="balanced_subsample", random_state=SEED, n_jobs=2),
        {"max_depth": [3, 5, 8], "min_samples_leaf": [8, 20]}),
    "boosting": (HistGradientBoostingClassifier(
        class_weight="balanced", max_iter=90, early_stopping=False, random_state=SEED),
        {"max_leaf_nodes": [5, 9], "min_samples_leaf": [16, 32],
         "learning_rate": [0.06], "l2_regularization": [2.0]}),
}
COMPLEXITY = {"logistic": 0, "forest": 1, "boosting": 2}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def tracker(root=ROOT):
    store = (root / "runtime" / "mlflow").resolve()
    store.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{store / 'tracking.sqlite'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = mlflow.MlflowClient()
    run_group = client.get_experiment_by_name(EXPERIMENT)
    if run_group is None:
        client.create_experiment(EXPERIMENT, artifact_location=(store / "artifacts").as_uri())
    return mlflow.set_experiment(EXPERIMENT)


def read_features(path):
    data = pd.read_csv(path, dtype={"group": str})
    if data.sample_id.duplicated().any() or not set(data.label).issubset(CLASSES):
        raise ValueError(f"Invalid sample IDs or labels in {path}")
    cols = sorted(set().union(*map(set, SETS.values())))
    if not np.isfinite(data[cols].to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite features in {path}")
    return data


def folds(frame, k):
    required = set(CLASSES)
    for seed in range(SEED, SEED + 128):
        split = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
        plan = list(split.split(frame, frame.label, frame.group))
        if all(set(frame.iloc[a].label) == set(frame.iloc[b].label) == required
               and not set(frame.iloc[a].group) & set(frame.iloc[b].group)
               for a, b in plan):
            return seed, plan
    raise ValueError(f"No class-complete grouped design supports {k} folds")


def chosen(rows, complexity):
    highest = max(r["macro_f1"] for r in rows)
    shortlist = [r for r in rows if highest - r["macro_f1"] <= TOLERANCE]
    return min(shortlist, key=lambda r: (complexity[r["family"]], -r["macro_f1"]))


def estimator(family, params):
    return clone(FAMILIES[family][0]).set_params(**params)


def tune(frame, cv, family, columns, context, search):
    scores = []
    for params in ParameterGrid(FAMILIES[family][1]):
        scores_by_fold = []
        train_by_fold = []
        start = perf_counter()
        for a, b in cv:
            fit, hold = frame.iloc[a], frame.iloc[b]
            fitted = estimator(family, params).fit(fit[columns], fit.label)
            scores_by_fold.append(float(macro(hold.label, fitted.predict(hold[columns]))))
            train_by_fold.append(float(macro(fit.label, fitted.predict(fit[columns]))))
        record = {"context": context, "family": family, "params": params,
                  "macro_f1": float(np.mean(scores_by_fold)),
                  "sd": float(np.std(scores_by_fold, ddof=1)), "train_macro_f1": float(np.mean(train_by_fold)),
                  "folds": scores_by_fold, "seconds": perf_counter() - start}
        search.append(record)
        scores.append(record)
    return max(scores, key=lambda r: r["macro_f1"])


def cross_group_candidates(left, right=None):
    """Prioritize similar foregrounds, with full-frame hash as corroboration."""
    from scipy.spatial.distance import cdist
    def bits(values):
        return np.asarray([[(int(value, 16) >> bit) & 1 for bit in range(63)] for value in values])
    within = right is None
    right = left if within else right
    crop = np.rint(cdist(bits(left.crop_phash), bits(right.crop_phash), metric="hamming") * 63).astype(np.uint8)
    frame = np.rint(cdist(bits(left.full_phash), bits(right.full_phash), metric="hamming") * 63).astype(np.uint8)
    rows = []
    for i, j in np.argwhere((crop <= 3) | ((frame <= 1) & (crop <= 8))):
        if within and j <= i:
            continue
        a, b = left.iloc[i], right.iloc[j]
        if a.group == b.group:
            continue
        rows.append({"left": a.sample_id, "right": b.sample_id, "left_group": a.group,
                     "right_group": b.group, "crop_distance": int(crop[i, j]),
                     "frame_distance": int(frame[i, j])})
    return rows


def review_gate(output, scope, rows):
    path = output / f"{scope}_duplicates.json"
    write_json(path, rows)
    if not rows:
        return
    review = output / f"{scope}_duplicates_review.json"
    if not review.exists():
        raise ValueError(f"Visually review {len(rows)} {scope} duplicate candidates before proceeding")
    record = json.loads(review.read_text())
    expected = {(r["left"], r["right"]) for r in rows}
    actual = {(r["left"], r["right"]) for r in record["pairs"] if r["decision"] == "distinct"}
    if record["candidate_sha256"] != digest(path) or expected != actual:
        raise ValueError(f"Unresolved {scope} perceptual candidates")


def development(output=ART):
    if (output / "frozen_selection.json").exists():
        raise ValueError("Development selection is already frozen")
    source = output / "development_features.csv"
    data = read_features(source)
    review_gate(output, "development", cross_group_candidates(data))
    experiment = tracker()
    outer_seed, outer = folds(data, 4)
    plan, inner = [], []
    for i, (a, b) in enumerate(outer, 1):
        part = data.iloc[a].reset_index(drop=True)
        inner_seed, cv = folds(part, 3)
        inner.append(cv)
        plan.append({"fold": i, "seed": outer_seed, "fit": sorted(set(part.group)),
                     "hold": sorted(set(data.iloc[b].group)), "inner_seed": inner_seed,
                     "inner": [{"fit": sorted(set(part.iloc[x].group)), "hold": sorted(set(part.iloc[y].group))}
                               for x, y in cv]})
    write_json(output / "cv_fold_manifest.json", plan)
    tags = {"plan_sha256": digest(ROOT / "plan.json"), "development_sha256": digest(source),
            "fold_sha256": digest(output / "cv_fold_manifest.json"),
            "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    preprocessing = json.loads((output / "preprocessing_freeze.json").read_text())
    search, comparisons = [], []

    def nested(family, feature_set, category):
        cols = SETS[feature_set]
        predictions = np.full((len(data), len(CLASSES)), np.nan)
        held_scores, fit_scores, timings = [], [], []
        with mlflow.start_run(run_name=f"{category}: {family} / {feature_set}", tags=tags) as run:
            mlflow.log_params({"family": family, "feature_set": feature_set,
                               "segmentation": preprocessing["method"], "features": ",".join(cols),
                               "records": len(data), "groups": data.group.nunique()})
            for i, (a, b) in enumerate(outer, 1):
                fit, hold = data.iloc[a].reset_index(drop=True), data.iloc[b]
                selected = tune(fit, inner[i - 1], family, cols, f"{category}:{feature_set}:outer{i}", search)
                start = perf_counter()
                model = estimator(family, selected["params"]).fit(fit[cols], fit.label)
                timings.append(perf_counter() - start)
                proba = model.predict_proba(hold[cols])
                if list(model.classes_) != CLASSES:
                    raise ValueError("Model probability columns have unexpected order")
                predictions[b] = proba
                fit_scores.append(float(macro(fit.label, model.predict(fit[cols]))))
                held_scores.append(float(macro(hold.label, np.asarray(CLASSES)[proba.argmax(axis=1)])))
                mlflow.log_metric("outer_fold_macro_f1", held_scores[-1], step=i)
                mlflow.log_metric("fit_fold_macro_f1", fit_scores[-1], step=i)
            result = metric_summary(data.label, predictions)
            row = {"family": family, "features": feature_set, **result,
                   "outer_mean": float(np.mean(held_scores)), "outer_sd": float(np.std(held_scores, ddof=1)),
                   "fit_mean": float(np.mean(fit_scores)), "fit_seconds": float(sum(timings)),
                   "run_id": run.info.run_id, "folds": held_scores}
            mlflow.log_metrics({key: value for key, value in row.items() if isinstance(value, (float, int))})
            mlflow.log_artifact(str(output / "cv_fold_manifest.json"))
        return row

    ablation = [nested("logistic", name, "Ablation") for name in SETS]
    representations = {r["features"]: r["macro_f1"] for r in ablation}
    representation = "normalized" if representations["combined"] - representations["normalized"] <= TOLERANCE else "combined"
    comparisons = [nested(family, representation, "Model comparison") for family in FAMILIES]
    candidates = [r for r in comparisons if r["family"] != "majority"]
    champion = chosen(candidates, COMPLEXITY)
    challenger = chosen([r for r in candidates if r is not champion], COMPLEXITY)
    choices = {}
    all_seed, all_cv = folds(data, 4)
    for role, chosen_row in (("champion", champion), ("challenger", challenger)):
        config = tune(data, all_cv, chosen_row["family"], SETS[representation], "refit", search)
        choices[role] = {**chosen_row, "params": config["params"]}

    rng = np.random.default_rng(SEED)
    learning = []
    for role, entry in choices.items():
        for fold, (a, b) in enumerate(outer, 1):
            train, hold = data.iloc[a], data.iloc[b]
            groups = np.asarray(sorted(train.group.unique()))
            for size in sorted({3, 5, 7, len(groups)} & set(range(1, len(groups) + 1))):
                for repeat in range(3 if size < len(groups) else 1):
                    subset = set(rng.choice(groups, size, replace=False))
                    fit = train[train.group.isin(subset)]
                    if set(fit.label) != set(CLASSES):
                        continue
                    cols = SETS[representation]
                    model = estimator(entry["family"], entry["params"]).fit(fit[cols], fit.label)
                    learning.append({"role": role, "fold": fold, "groups": size, "images": len(fit),
                                     "repeat": repeat, "fit_macro_f1": float(macro(fit.label, model.predict(fit[cols]))),
                                     "hold_macro_f1": float(macro(hold.label, model.predict(hold[cols])))})
    learn = pd.DataFrame(learning)
    learn.to_csv(output / "learning_curves.csv", index=False)
    by_group = learn.groupby(["groups", "role"])["hold_macro_f1"].mean().unstack()
    by_group.plot(marker="o", ylim=(0, 1), title="Development learning curves by packet count")
    plt.ylabel("Outer-fold macro-F1")
    plt.tight_layout()
    plt.savefig(output / "learning_curves.png", dpi=160)
    plt.close()
    pd.Series(representations).plot.bar(rot=30, ylim=(0, 1), title="Development feature ablations")
    plt.ylabel("Nested out-of-fold macro-F1")
    plt.tight_layout()
    plt.savefig(output / "validation_comparison.png", dpi=160)
    plt.close()
    counts = pd.crosstab(data.group, data.label).reindex(columns=CLASSES)
    counts.plot.bar(stacked=True, rot=0, title="Accepted development records by packet")
    plt.tight_layout()
    plt.savefig(output / "training_classes.png", dpi=160)
    plt.close()
    for file, records in (("validation_comparison.json", comparisons), ("ablations.json", ablation),
                          ("hyperparameter_search.json", search)):
        write_json(output / file, records)
    with mlflow.start_run(run_name="Grouped hyperparameter search and learning curves", tags=tags):
        for file in ("validation_comparison.json", "ablations.json", "hyperparameter_search.json",
                     "learning_curves.csv", "learning_curves.png", "development_audit.json",
                     "preprocessing_freeze.json"):
            mlflow.log_artifact(str(output / file))
    sources = [Path(__file__), Path("src/v2/expanded_features.py"), Path("src/v2/features.py"),
               Path("scripts/acquire_expanded_wheatseedbelt.py")]
    freeze = {**choices, "features": SETS[representation], "representation": representation,
              "cv_seed": all_seed, "experiment_id": experiment.experiment_id, **tags,
              "code_sha256": {str(path): digest(path) for path in sources},
              "preprocessing_sha256": digest(output / "preprocessing_freeze.json"),
              "selection_tolerance": TOLERANCE, "metric": "nested development out-of-fold macro-F1"}
    write_json(output / "frozen_selection.json", freeze)
    print(json.dumps(freeze, indent=2))


def packet_intervals(predictions, replicates=2000):
    """Verify shared outcomes and resample paired packet confusion matrices."""
    names = list(predictions)
    first = predictions[names[0]].set_index("sample_id")
    groups = sorted(set(first.group))
    blocks = []
    for name in names:
        other = predictions[name].set_index("sample_id").loc[first.index]
        if not first.actual.equals(other.actual) or not first.group.equals(other.group):
            raise ValueError("Predictions do not share the same labeled population")
        blocks.append([confusion_matrix(other.loc[other.group == g, "actual"],
                                        other.loc[other.group == g, "predicted"], labels=CLASSES)
                       for g in groups])
    count = np.asarray(blocks)
    draw = np.random.default_rng(SEED).integers(len(groups), size=(replicates, len(groups)))
    totals = count[:, draw].sum(axis=2)
    actual = totals.sum(axis=-1)
    diag = np.diagonal(totals, axis1=-2, axis2=-1)
    usable = (actual[0] > 0).all(axis=1)
    f1 = (2 * diag / np.maximum(actual + totals.sum(axis=-2), 1)).mean(axis=-1)
    accuracy = diag.sum(axis=-1) / actual.sum(axis=-1)
    if not usable.any():
        raise ValueError("No bootstrap draws cover every class")
    return {
        "replicates": int(usable.sum()),
        "per_role": {name: {"macro_f1": np.quantile(f1[i, usable], [.025, .975]).tolist(),
                            "accuracy": np.quantile(accuracy[i, usable], [.025, .975]).tolist()}
                     for i, name in enumerate(names)},
        "challenger_minus_champion_macro_f1": np.quantile((f1[1] - f1[0])[usable], [.025, .975]).tolist(),
    }


def final(output=ART):
    freeze = json.loads((output / "frozen_selection.json").read_text())
    if (output / "final_results.json").exists():
        raise ValueError("Benchmark evaluation already completed. Verify the saved predictions instead.")
    if (digest(output / "development_features.csv") != freeze["development_sha256"]
            or digest(output / "preprocessing_freeze.json") != freeze["preprocessing_sha256"]
            or any(digest(p) != h for p, h in freeze["code_sha256"].items())):
        raise ValueError("Frozen code or development inputs have changed")
    fit = read_features(output / "development_features.csv")
    test = read_features(output / "test_features.csv")
    if set(fit.group) & set(test.group) or set(fit.raw_sha256) & set(test.raw_sha256):
        raise ValueError("An accession or exact capture crosses development and test")
    review_gate(output, "benchmark", cross_group_candidates(fit, test))
    prior = output / "previously_scored_ids.txt"
    previously_exposed = set(prior.read_text().splitlines())
    if len(previously_exposed) != 423:
        raise ValueError("The prior test-exposure inventory is incomplete")
    manifest = pd.read_csv(output / "test_manifest.csv", dtype={"group": str})
    test_audit = json.loads((output / "test_audit.json").read_text())
    experiment = tracker()
    client = mlflow.MlflowClient()
    columns = freeze["features"]
    model_dir = ROOT / "runtime" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    lock = output / "final_started.json"
    state = {"selection_sha256": digest(output / "frozen_selection.json"),
             "test_sha256": digest(output / "test_features.csv"),
             "test_manifest_sha256": digest(output / "test_manifest.csv"),
             "benchmark": "subsequent evaluation on previously used test groups"}
    if lock.exists():
        if json.loads(lock.read_text()) != state:
            raise ValueError("The previously opened benchmark inputs changed")
    else:
        with lock.open("x") as file:
            json.dump(state, file, indent=2)
    outcomes, predictions = {}, {}
    for role in ("champion", "challenger"):
        choice = freeze[role]
        native = model_dir / f"{role}.joblib"
        fit_record = model_dir / f"{role}_fit.json"
        output_file = output / f"{role}_predictions.csv"
        record = output / f"{role}_evaluation.json"
        if record.exists():
            previous = json.loads(record.read_text())
            if (previous["predictions_sha256"] != digest(output_file)
                    or previous["native_sha256"] != digest(native)):
                raise ValueError(f"Completed {role} evidence no longer matches its hashes")
            outcomes[role] = previous
            predictions[role] = pd.read_csv(output_file, dtype={"group": str})
            continue
        if native.exists() and fit_record.exists():
            previous = json.loads(fit_record.read_text())
            if previous["selection_sha256"] != state["selection_sha256"] or previous["native_sha256"] != digest(native):
                raise ValueError(f"Saved fit provenance differs for {role}")
            model = joblib.load(native)
            elapsed = previous["fit_seconds"]
        else:
            if output_file.exists():
                raise ValueError(f"{role} predictions have no matching fitted model")
            start = perf_counter()
            model = estimator(choice["family"], choice["params"]).fit(fit[columns], fit.label)
            elapsed = perf_counter() - start
            joblib.dump(model, native)
            write_json(fit_record, {"selection_sha256": state["selection_sha256"],
                                    "native_sha256": digest(native), "fit_seconds": elapsed})
        if not output_file.exists():
            start = perf_counter()
            probability = model.predict_proba(test[columns])
            predict_seconds = perf_counter() - start
            data = test[["sample_id", "label", "group"]].rename(columns={"label": "actual"}).copy()
            data["previously_scored_image"] = data.sample_id.isin(previously_exposed)
            data["predicted"] = np.asarray(CLASSES)[probability.argmax(axis=1)]
            data[CLASSES] = probability
            temporary = output_file.with_suffix(".tmp")
            data.to_csv(temporary, index=False)
            temporary.replace(output_file)
            timing = output / f"{role}_prediction_timing.json"
            write_json(timing, {"seconds": predict_seconds, "predictions_sha256": digest(output_file)})
        timing = output / f"{role}_prediction_timing.json"
        predict_seconds = json.loads(timing.read_text())["seconds"] if timing.exists() else None
        data = pd.read_csv(output_file, dtype={"group": str})
        expected = test[["sample_id", "label", "group"]].rename(columns={"label": "actual"}).reset_index(drop=True)
        if (not np.allclose(data[CLASSES].sum(axis=1), 1)
                or not data[["sample_id", "actual", "group"]].equals(expected)):
            raise ValueError("Persisted probabilities or benchmark identities do not match")
        predictions[role] = data
        measures = metric_summary(data.actual, data[CLASSES])
        errors = output / f"{role}_errors.csv"
        data.loc[data.predicted != data.actual].to_csv(errors, index=False)
        with mlflow.start_run(run_name=f"{role} benchmark evaluation", tags={
                "selection_sha256": digest(output / "frozen_selection.json"),
                "test_manifest_sha256": digest(output / "test_manifest.csv"),
                "benchmark_exposure": "previously used packet groups"}) as run:
            mlflow.log_params({"family": choice["family"], "features": ",".join(columns),
                               "test_records": len(data), "test_groups": data.group.nunique(), **choice["params"]})
            run_metrics = {**measures, "fit_seconds": elapsed, "coverage": len(data) / len(manifest)}
            if predict_seconds is not None:
                run_metrics["predict_seconds"] = predict_seconds
            mlflow.log_metrics(run_metrics)
            synthetic_example = pd.DataFrame(np.ones((1, len(columns))), columns=columns)
            saved = mlflow.sklearn.log_model(model, "model", input_example=synthetic_example)
            registered = mlflow.register_model(saved.model_uri, REGISTRY)
            client.set_registered_model_alias(REGISTRY, role, registered.version)
            expected = model.predict_proba(fit[columns].head(8))
            for ref in (f"{REGISTRY}@{role}", f"{REGISTRY}/{registered.version}"):
                loaded = mlflow.sklearn.load_model(f"models:/{ref}")
                if not np.allclose(loaded.predict_proba(fit[columns].head(8)), expected):
                    raise ValueError(f"Registry reload differs: {ref}")
            matrix = confusion_matrix(data.actual, data.predicted, labels=CLASSES)
            fig, ax = plt.subplots()
            display = ax.imshow(matrix, cmap="Greens")
            for y, x in np.ndindex(matrix.shape):
                ax.text(x, y, str(matrix[y, x]), ha="center", va="center",
                        color="white" if display.norm(matrix[y, x]) >= .63 else "black")
            ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
                   xlabel="Predicted appearance", ylabel="Expert label", title=f"{role.title()} benchmark")
            fig.tight_layout()
            fig.savefig(output / f"{role}_confusion.png", dpi=160)
            plt.close(fig)
            fig, ax = plt.subplots()
            for label in CLASSES:
                p, r, _ = precision_recall_curve(data.actual == label, data[label])
                ax.plot(r, p, label=label)
            ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
            ax.legend()
            fig.tight_layout()
            fig.savefig(output / f"{role}_precision_recall.png", dpi=160)
            plt.close(fig)
            outcomes[role] = {
                **measures, "fit_seconds": elapsed, "predict_seconds": predict_seconds,
                "family": choice["family"], "run_id": run.info.run_id,
                "registry_version": str(registered.version), "native_sha256": digest(native),
                "predictions_sha256": digest(output_file), "confusion": matrix.tolist(),
                "classification_report": classification_report(data.actual, data.predicted,
                                                                labels=CLASSES, output_dict=True, zero_division=0),
                "per_group": {group: {"n": len(rows), "accuracy": float(accuracy_score(rows.actual, rows.predicted))}
                              for group, rows in data.groupby("group")},
            }
            for name in (output_file, errors, output / f"{role}_confusion.png",
                         output / f"{role}_precision_recall.png", lock):
                mlflow.log_artifact(str(name))
            write_json(record, outcomes[role])
    intervals = packet_intervals(predictions)
    for role, result in outcomes.items():
        result["bootstrap_95"] = intervals["per_role"][role]
        file = output / f"{role}_evaluation.json"
        write_json(file, result)
        client.log_artifact(result["run_id"], str(file))
    write_json(output / "final_results.json", {**outcomes, "paired_bootstrap": intervals,
               "mlflow_experiment_id": experiment.experiment_id, "eligible_test": len(manifest),
               "retained_test": len(test), "test_groups": len(test_audit["groups"]),
               "prior_scored_accepted": int(predictions["champion"].previously_scored_image.sum())})
    mlflow.search_runs([experiment.experiment_id]).to_csv(output / "mlflow_runs.csv", index=False)
    print(json.dumps(outcomes, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["development", "final"])
    (development if parser.parse_args().stage == "development" else final)()
