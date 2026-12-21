"""Validation-driven model selection and a frozen held-out evaluation."""
import argparse
import hashlib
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
from mlflow import MlflowClient
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, log_loss, precision_recall_curve,
                             roc_auc_score)
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import ARTIFACTS, BACKGROUND, CLASSES, FEATURES, ROOT

SEED = 42
EXPERIMENT = "Grain Quality V2 — WheatSeedBelt"
REGISTRY = "grain-quality-v2"
FAMILIES = {
    "majority": (DummyClassifier(strategy="prior"), {}),
    "logistic": (make_pipeline(StandardScaler(), LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=SEED,
    )), {"logisticregression__C": [0.05, 0.2, 1.0, 5.0]}),
    "forest": (RandomForestClassifier(
        n_estimators=180, class_weight="balanced_subsample", random_state=SEED, n_jobs=2,
    ), {"max_depth": [5, 10, None], "min_samples_leaf": [2, 5]}),
    "boosting": (HistGradientBoostingClassifier(
        max_iter=150, class_weight="balanced", random_state=SEED, early_stopping=False,
    ), {"max_leaf_nodes": [7, 15], "learning_rate": [0.05, 0.12]}),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def tracker(root=ROOT):
    tracking = (root / "mlflow").resolve()
    tracking.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{tracking / 'tracking.sqlite'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient()
    existing = client.get_experiment_by_name(EXPERIMENT)
    if existing is None:
        client.create_experiment(EXPERIMENT, artifact_location=(tracking / "artifacts").as_uri())
    return mlflow.set_experiment(EXPERIMENT)


def macro(y, predicted):
    return f1_score(y, predicted, labels=CLASSES, average="macro", zero_division=0)


def model(family, params):
    return clone(FAMILIES[family][0]).set_params(**params)


def grouped_folds(train):
    """Use the first prespecified group split with all classes in each fold."""
    expected = set(CLASSES)
    for fold_seed in range(SEED, SEED + 128):
        split = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=fold_seed)
        folds = list(split.split(train[FEATURES], train.label, train.group))
        if all(
            not set(train.iloc[fit].group) & set(train.iloc[hold].group)
            and set(train.iloc[fit].label) == set(train.iloc[hold].label) == expected
            for fit, hold in folds
        ):
            return fold_seed, folds
    raise ValueError("No eligible four-fold group split represents every class in every fold")


def metric_summary(y, probabilities):
    choice = np.asarray(CLASSES)[np.asarray(probabilities).argmax(axis=1)]
    return {
        "macro_f1": float(macro(y, choice)),
        "accuracy": float(accuracy_score(y, choice)),
        "balanced_accuracy": float(balanced_accuracy_score(y, choice)),
        "multiclass_log_loss": float(log_loss(y, probabilities, labels=CLASSES)),
        "roc_auc_macro_ovr": float(roc_auc_score(y, probabilities, labels=CLASSES, multi_class="ovr")),
    }


def review_gate(output):
    audit = json.loads((output / "data_audit.json").read_text())
    if audit["cross_split_near_duplicate_candidates"]:
        decision = output / "near_duplicate_review.json"
        if not decision.is_file():
            raise ValueError("Review cross-partition near-duplicate candidates before fitting")
        approved = json.loads(decision.read_text())
        if approved["audit_sha256"] != digest(output / "data_audit.json") or not approved["all_distinct"]:
            raise ValueError("Near-duplicate review must resolve every candidate for this audit revision")


def plot_development(train, validations, learning, output):
    order = ["FDK", "Healthy", "Unhealthy"]
    train.label.value_counts().reindex(order).plot.bar(color="#45674a", rot=0)
    plt.ylabel("Retained images")
    plt.title("Training class distribution")
    plt.tight_layout()
    plt.savefig(output / "training_classes.png", dpi=160)
    plt.close()
    counts = train.groupby(["group", "label"]).size().unstack(fill_value=0)
    counts.reindex(columns=CLASSES, fill_value=0).plot.bar(stacked=True, rot=0)
    plt.xlabel("Training accession prefix")
    plt.ylabel("Retained images")
    plt.tight_layout()
    plt.savefig(output / "training_group_support.png", dpi=160)
    plt.close()
    train[FEATURES].corr(method="spearman").to_csv(output / "training_spearman.csv")
    train.groupby("label")["axis_ratio"].plot.kde(legend=True)
    plt.xlabel("Major to minor axis ratio")
    plt.tight_layout()
    plt.savefig(output / "training_axis_ratio.png", dpi=160)
    plt.close()
    pd.Series({r["family"]: r["validation_macro_f1"] for r in validations}).plot.bar(
        color="#45674a", rot=15
    )
    plt.ylim(0, 1)
    plt.ylabel("Macro-F1")
    plt.title("Validation model comparison")
    plt.tight_layout()
    plt.savefig(output / "validation_comparison.png", dpi=160)
    plt.close()
    fig, ax = plt.subplots()
    for name, group in learning.groupby("family"):
        means = group.groupby("groups")["validation_macro_f1"].mean()
        ax.plot(means.index, means.values, marker="o", label=name)
    ax.set(xlabel="Training accession groups", ylabel="Validation macro-F1", ylim=(0, 1),
           title="Learning curves on held-out validation groups")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=160)
    plt.close(fig)


def validation_phase(output=ARTIFACTS):
    if (output / "frozen_selection.json").exists():
        raise ValueError("Selection is frozen. Use a new workspace for a separate experiment")
    review_gate(output)
    manifest = output / "feature_manifest.csv"
    dataset = pd.read_csv(manifest, dtype={"group": str})
    train = dataset.loc[dataset.split == "train"].reset_index(drop=True)
    validation = dataset.loc[dataset.split == "validation"].reset_index(drop=True)
    fold_seed, folds = grouped_folds(train)
    tracker()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    source_files = list(Path("src/v2").glob("*.py")) + [Path("scripts/acquire_wheatseedbelt.py")]
    data_hash = digest(manifest)
    source_hashes = {str(p): digest(p) for p in sorted(source_files)}
    mlflow_tags = {"data_sha256": data_hash, "git_revision": revision, "random_seed": str(SEED),
                   "release": "WheatSeedBelt labeled release, 2023-08-11 archive",
                   "group_cv_seed": str(fold_seed)}
    fold_manifest = [
        {"fold": i + 1, "seed": fold_seed, "fit_groups": sorted(set(train.iloc[a].group)),
         "score_groups": sorted(set(train.iloc[b].group))}
        for i, (a, b) in enumerate(folds)
    ]
    write_json(output / "cv_fold_manifest.json", fold_manifest)
    search, comparison = [], []
    for family, (_, grid) in FAMILIES.items():
        options = []
        for params in ParameterGrid(grid):
            train_scores, fold_scores = [], []
            started = perf_counter()
            with mlflow.start_run(run_name=f"{family} group cross-validation", tags=mlflow_tags) as run:
                mlflow.log_params({"family": family, **params})
                for fold, (fit, hold) in enumerate(folds, 1):
                    a, b = train.iloc[fit], train.iloc[hold]
                    candidate = model(family, params).fit(a[FEATURES], a.label)
                    train_scores.append(macro(a.label, candidate.predict(a[FEATURES])))
                    fold_scores.append(macro(b.label, candidate.predict(b[FEATURES])))
                    mlflow.log_metric("cv_fold_macro_f1", fold_scores[-1], step=fold)
                result = {"family": family, "params": params, "cv_macro_f1": float(np.mean(fold_scores)),
                          "cv_sd": float(np.std(fold_scores, ddof=1)), "cv_fit_macro_f1": float(np.mean(train_scores)),
                          "cv_seconds": perf_counter() - started, "run_id": run.info.run_id}
                mlflow.log_metrics({k: v for k, v in result.items() if k.startswith("cv_")})
                mlflow.log_artifact(str(output / "cv_fold_manifest.json"))
                search.append(result)
                options.append(result)
        best = max(options, key=lambda r: r["cv_macro_f1"])
        with mlflow.start_run(run_name=f"{family} held-out validation", tags=mlflow_tags) as run:
            started = perf_counter()
            fitted = model(family, best["params"]).fit(train[FEATURES], train.label)
            fit_seconds = perf_counter() - started
            started = perf_counter()
            probabilities = fitted.predict_proba(validation[FEATURES])
            predict_seconds = perf_counter() - started
            metrics = metric_summary(validation.label, probabilities)
            val_metrics = {f"validation_{key}": value for key, value in metrics.items()}
            mlflow.log_params({"family": family, **best["params"]})
            mlflow.log_metrics({**val_metrics, "fit_seconds": fit_seconds, "predict_seconds": predict_seconds})
            comparison.append({**best, **val_metrics, "fit_seconds": fit_seconds,
                               "predict_seconds": predict_seconds, "validation_run_id": run.info.run_id})

    with mlflow.start_run(run_name="Background-only validation diagnostic", tags=mlflow_tags):
        nuisance = model("forest", {"max_depth": 5, "min_samples_leaf": 5}).fit(
            train[BACKGROUND], train.label
        )
        background = metric_summary(validation.label, nuisance.predict_proba(validation[BACKGROUND]))
        mlflow.log_metrics(background)
    ranks = sorted((r for r in comparison if r["family"] != "majority"),
                   key=lambda r: (-r["validation_macro_f1"], -r["cv_macro_f1"], r["family"]))
    ranked_groups = sorted(set(train.group))
    rng = np.random.default_rng(SEED)
    learning = []
    for row in ranks:
        for group_count in (2, 4, 6, 8):
            if group_count > len(ranked_groups):
                continue
            for attempt in range(5 if group_count < len(ranked_groups) else 1):
                selected = set(rng.choice(ranked_groups, size=group_count, replace=False))
                subset = train.loc[train.group.isin(selected)]
                if set(subset.label) != set(CLASSES):
                    continue
                fit = model(row["family"], row["params"]).fit(subset[FEATURES], subset.label)
                learning.append({"family": row["family"], "groups": group_count, "replicate": attempt,
                                 "group_ids": ",".join(sorted(selected)),
                                 "training_macro_f1": macro(subset.label, fit.predict(subset[FEATURES])),
                                 "validation_macro_f1": macro(validation.label, fit.predict(validation[FEATURES]))})
    learning = pd.DataFrame(learning)
    learning.to_csv(output / "learning_curves.csv", index=False)
    write_json(output / "hyperparameter_search.json", search)
    write_json(output / "validation_comparison.json", comparison)
    plot_development(train, comparison, learning, output)
    with mlflow.start_run(run_name="Validation protocol and learning curves", tags=mlflow_tags):
        for name in ("learning_curves.csv", "learning_curves.png", "validation_comparison.png",
                     "training_classes.png", "training_axis_ratio.png", "training_group_support.png",
                     "training_spearman.csv", "hyperparameter_search.json",
                     "validation_comparison.json"):
            mlflow.log_artifact(str(output / name))
    frozen = {"seed": SEED, "feature_manifest_sha256": data_hash, "code_revision": revision,
              "source_sha256": source_hashes, "validation_background": background,
              "metric": "validation macro-F1, then training group CV macro-F1, then family name",
              "champion": ranks[0], "challenger": ranks[1]}
    write_json(output / "frozen_selection.json", frozen)
    print(json.dumps(frozen, indent=2))


def cluster_interval(predictions, replicates=2000):
    """Resample held-out accession groups, keeping all kernels in each draw together."""
    groups = [part for _, part in predictions.groupby("group")]
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(replicates):
        chosen = [groups[i] for i in rng.integers(0, len(groups), size=len(groups))]
        draw = pd.concat(chosen, ignore_index=True)
        if len(set(draw.actual)) == len(CLASSES):
            values.append([macro(draw.actual, draw.predicted), accuracy_score(draw.actual, draw.predicted)])
    limits = np.quantile(values, [0.025, 0.975], axis=0)
    return {"macro_f1": limits[:, 0].tolist(), "accuracy": limits[:, 1].tolist(), "replicates": len(values)}


def final_phase(output=ARTIFACTS):
    if (output / "final_started.json").exists():
        raise ValueError("Final evaluation was already opened. Inspect preserved predictions before retrying")
    frozen_path = output / "frozen_selection.json"
    frozen = json.loads(frozen_path.read_text())
    manifest = output / "feature_manifest.csv"
    if digest(manifest) != frozen["feature_manifest_sha256"] or any(
        digest(Path(name)) != value for name, value in frozen["source_sha256"].items()
    ):
        raise ValueError("The frozen evaluation inputs changed")
    if max(frozen["champion"]["validation_macro_f1"], frozen["validation_background"]["macro_f1"]) > 0.92:
        raise ValueError("Unexpectedly high validation performance. Review capture shortcuts before test access")
    review_gate(output)
    all_rows = pd.read_csv(manifest, dtype={"group": str})
    dev = all_rows.loc[all_rows.split != "test"]
    test = all_rows.loc[all_rows.split == "test"]
    if set(dev.group) & set(test.group):
        raise ValueError("Held-out accession overlap")
    experiment = tracker()
    client = MlflowClient()
    models = ROOT / "models"
    models.mkdir(parents=True, exist_ok=True)
    protocol = {"frozen_sha256": digest(frozen_path), "train_rows": len(dev), "test_rows": len(test),
                "mlflow_experiment_id": experiment.experiment_id}
    write_json(output / "final_started.json", protocol)
    results = {}
    for role in ("champion", "challenger"):
        config = frozen[role]
        with mlflow.start_run(run_name=f"{role} final evaluation", tags={"role": role}) as run:
            started = perf_counter()
            fit = model(config["family"], config["params"]).fit(dev[FEATURES], dev.label)
            fit_seconds = perf_counter() - started
            started = perf_counter()
            probabilities = fit.predict_proba(test[FEATURES])
            predict_seconds = perf_counter() - started
            path = output / f"{role}_predictions.csv"
            predictions = test[["group", "sample_id", "label"]].rename(columns={"label": "actual"}).copy()
            predictions["predicted"] = np.asarray(CLASSES)[probabilities.argmax(axis=1)]
            predictions[CLASSES] = probabilities
            predictions.to_csv(path, index=False)
            saved = pd.read_csv(path, dtype={"group": str})
            measured = metric_summary(saved.actual, saved[CLASSES].to_numpy())
            confusion = confusion_matrix(saved.actual, saved.predicted, labels=CLASSES)
            fig, ax = plt.subplots()
            ax.imshow(confusion, cmap="Greens")
            for y, x in np.ndindex(confusion.shape):
                ax.text(x, y, str(confusion[y, x]), ha="center", va="center")
            ax.set(xticks=range(len(CLASSES)), yticks=range(len(CLASSES)), xticklabels=CLASSES,
                   yticklabels=CLASSES, xlabel="Predicted", ylabel="Observed", title=f"{role.title()} test predictions")
            fig.tight_layout()
            figure = output / f"{role}_confusion.png"
            fig.savefig(figure, dpi=160)
            plt.close(fig)
            fig, ax = plt.subplots()
            for name in CLASSES:
                precision, recall, _ = precision_recall_curve(saved.actual == name, saved[name])
                ax.plot(recall, precision, label=name)
            ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1),
                   title=f"{role.title()} held-out precision–recall")
            ax.legend()
            fig.tight_layout()
            pr_figure = output / f"{role}_precision_recall.png"
            fig.savefig(pr_figure, dpi=160)
            plt.close(fig)
            misclassified = output / f"{role}_errors.csv"
            saved.loc[saved.actual != saved.predicted].to_csv(misclassified, index=False)
            joblib.dump(fit, models / f"{role}.joblib")
            model_info = mlflow.sklearn.log_model(fit, "model", input_example=dev[FEATURES].head(2))
            version = mlflow.register_model(model_info.model_uri, REGISTRY)
            client.set_registered_model_alias(REGISTRY, role, version.version)
            loaded = mlflow.sklearn.load_model(f"models:/{REGISTRY}@{role}")
            if not np.allclose(loaded.predict_proba(dev[FEATURES].head(5)), fit.predict_proba(dev[FEATURES].head(5))):
                raise ValueError(f"Registry reload differs for {role}")
            results[role] = {
                **measured, "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
                "family": config["family"], "bootstrap_95": cluster_interval(saved),
                "classification_report": classification_report(saved.actual, saved.predicted, labels=CLASSES,
                                                               output_dict=True, zero_division=0),
                "confusion": confusion.tolist(), "run_id": run.info.run_id,
                "registry_version": str(version.version), "predictions_sha256": digest(path),
                "per_group_accuracy": {key: accuracy_score(chunk.actual, chunk.predicted)
                                       for key, chunk in saved.groupby("group")},
            }
            result_file = output / f"{role}_evaluation.json"
            write_json(result_file, results[role])
            mlflow.log_params({"family": config["family"], "seed": SEED, **config["params"]})
            mlflow.log_metrics({**measured, "fit_seconds": fit_seconds, "predict_seconds": predict_seconds})
            for artifact in (path, figure, pr_figure, misclassified, result_file, frozen_path):
                mlflow.log_artifact(str(artifact))
    write_json(output / "final_results.json", {**protocol, **results})
    mlflow.search_runs([experiment.experiment_id]).to_csv(output / "mlflow_runs.csv", index=False)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["select", "final"])
    options = parser.parse_args()
    (validation_phase if options.phase == "select" else final_phase)()
