"""Complementary exploratory nested evaluation on all accepted WheatSeedBelt groups."""
import json
from pathlib import Path
from time import perf_counter

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold

from .expanded_experiment import (ART, CLASSES, FAMILIES, SEED, SETS, digest, estimator,
                                  folds, macro, metric_summary, plt, read_features, tracker, tune, write_json)

OUT = Path("artifacts/nested")
NAME = "WheatSeedBelt — Nested Grouped Evaluation"
CONTROLS = ("background", "position", "shape", "color", "texture", "combined")
SPECS = [(family, "normalized") for family in FAMILIES] + [("logistic", x) for x in CONTROLS]


def inputs():
    features, manifests = {}, {}
    for cohort, hash_file, key in (
        ("development", "frozen_selection.json", "development_sha256"),
        ("test", "final_started.json", "test_sha256"),
    ):
        path = ART / f"{cohort}_features.csv"
        expected = json.loads((ART / hash_file).read_text())[key]
        if digest(path) != expected:
            raise ValueError(f"Changed frozen feature file: {path}")
        features[cohort] = read_features(path)
        manifests[cohort] = pd.read_csv(ART / f"{cohort}_manifest.csv", dtype={"group": str})
        columns = ["sample_id", "group", "label", "raw_sha256"]
        one = features[cohort][columns].sort_values("sample_id").reset_index(drop=True)
        two = manifests[cohort].loc[manifests[cohort].accepted, columns].sort_values("sample_id").reset_index(drop=True)
        if not one.equals(two):
            raise ValueError(f"Accepted source manifest mismatch for {cohort}")
    data = pd.concat(features.values(), ignore_index=True).sort_values("sample_id").reset_index(drop=True)
    if data.sample_id.duplicated().any() or data.raw_sha256.duplicated().any():
        raise ValueError("Combined accepted cohort has repeated IDs or original captures")
    return data


def design(data):
    """Pick the most balanced class-complete design from a fixed seed range."""
    required = set(CLASSES)
    candidates = []
    for seed in range(SEED, SEED + 128):
        outer = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(data, data.label, data.group))
        if not all(set(data.iloc[a].label) == set(data.iloc[b].label) == required for a, b in outer):
            continue
        sizes = np.asarray([len(b) for _, b in outer])
        deviation = np.abs(sizes - len(data) / 5)
        candidates.append(((float(deviation.max()), float(deviation.sum()), seed), outer))
    if not candidates:
        raise ValueError("Five class-complete outer folds are infeasible")
    for (_, _, seed), outer in sorted(candidates, key=lambda item: item[0]):
        try:
            inner = [folds(data.iloc[a].reset_index(drop=True), 3) for a, _ in outer]
        except ValueError:
            continue
        return seed, outer, inner
    raise ValueError("No five-fold outer design supports class-complete inner validation")


def partition(rows):
    return {"records": len(rows), "classes": {key: int((rows.label == key).sum()) for key in CLASSES},
            "groups": {str(k): int(v) for k, v in rows.group.value_counts().sort_index().items()}}


def interval(predictions):
    """Paired resampling of fixed predictions, clustered by accession."""
    groups = sorted(predictions.group.unique())
    blocks = np.asarray([confusion_matrix(x.actual, x.predicted, labels=CLASSES)
                         for g in groups for x in [predictions.loc[predictions.group == g]]])
    sample = np.random.default_rng(SEED).integers(len(groups), size=(2000, len(groups)))
    counts = blocks[sample].sum(axis=1)
    actual, predicted = counts.sum(axis=2), counts.sum(axis=1)
    correct = np.diagonal(counts, axis1=1, axis2=2)
    allowed = (actual > 0).all(axis=1)
    f1 = (2 * correct / np.maximum(actual + predicted, 1)).mean(axis=1)
    accuracy = correct.sum(axis=1) / counts.sum(axis=(1, 2))
    return {"macro_f1": np.quantile(f1[allowed], [.025, .975]).tolist(),
            "accuracy": np.quantile(accuracy[allowed], [.025, .975]).tolist(),
            "usable_replicates": int(allowed.sum())}


def evaluate(data, outer, inner, family, feature_set):
    columns = SETS[feature_set]
    saved, metrics, tuning = [], [], []
    for i, ((a, b), (_, cv)) in enumerate(zip(outer, inner, strict=True), 1):
        fit, hold = data.iloc[a].reset_index(drop=True), data.iloc[b]
        chosen = tune(fit, cv, family, columns, f"outer_{i}", tuning)
        start = perf_counter()
        model = estimator(family, chosen["params"]).fit(fit[columns], fit.label)
        fit_time = perf_counter() - start
        if list(model.classes_) != CLASSES:
            raise ValueError("Unexpected probability class order")
        start = perf_counter()
        probabilities = model.predict_proba(hold[columns])
        inference_time = perf_counter() - start
        rows = hold[["sample_id", "group", "label"]].rename(columns={"label": "actual"}).copy()
        rows["fold"] = i
        rows["predicted"] = np.asarray(CLASSES)[probabilities.argmax(axis=1)]
        rows[CLASSES] = probabilities
        saved.append(rows)
        metrics.append({"fold": i, "fit_records": len(fit), "evaluation_records": len(hold),
                        "inner_validation_macro_f1": chosen["macro_f1"], "params": chosen["params"],
                        "fit_macro_f1": float(macro(fit.label, model.predict(fit[columns]))),
                        "fit_seconds": fit_time, "inference_seconds": inference_time,
                        **metric_summary(hold.label, probabilities)})
    pred = pd.concat(saved, ignore_index=True)
    summary = summarize(pred)
    for key in ("macro_f1", "accuracy", "balanced_accuracy"):
        values = [row[key] for row in metrics]
        summary[f"outer_mean_{key}"] = float(np.mean(values))
        summary[f"outer_sd_{key}"] = float(np.std(values, ddof=1))
    summary["fit_mean_macro_f1"] = float(np.mean([row["fit_macro_f1"] for row in metrics]))
    return pred, {"family": family, "representation": feature_set, **summary, "folds": metrics}, tuning


def summarize(pred):
    return {**metric_summary(pred.actual, pred[CLASSES]),
            "weighted_f1": float(f1_score(pred.actual, pred.predicted, average="weighted")),
            "classification_report": classification_report(pred.actual, pred.predicted, labels=CLASSES,
                                                            output_dict=True, zero_division=0),
            "confusion": confusion_matrix(pred.actual, pred.predicted, labels=CLASSES).tolist(),
            "cluster_95": interval(pred),
            "packets": {str(g): {"records": len(x), "accuracy": float((x.actual == x.predicted).mean())}
                        for g, x in pred.groupby("group")}}


def learning_curve(data, outer):
    """Same evaluation packets at each size, with a prespecified fixed logistic C."""
    rng = np.random.default_rng(SEED)
    results = []
    cols = SETS["normalized"]
    for i, (a, b) in enumerate(outer, 1):
        fit, hold = data.iloc[a], data.iloc[b]
        groups = sorted(fit.group.unique())
        for rep in range(5):
            order = rng.permutation(groups)
            for size in (8, 12, 16, 20, len(groups)):
                if size > len(groups) or (size == len(groups) and rep):
                    continue
                sub = fit.loc[fit.group.isin(order[:size])]
                if set(sub.label) != set(CLASSES):
                    continue
                classifier = estimator("logistic", {"logisticregression__C": 0.05}).fit(sub[cols], sub.label)
                results.append({"fold": i, "repeat": rep, "fit_groups": size, "fit_records": len(sub),
                                "fit_fraction": size / len(groups),
                                "macro_f1": float(macro(hold.label, classifier.predict(hold[cols])))})
    return pd.DataFrame(results)


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    if (OUT / "comparison.json").exists():
        raise FileExistsError("Completed nested results already exist")
    data = inputs()
    seed, outer, inner = design(data)
    assignments = []
    for i, ((a,b), (inner_seed, splits)) in enumerate(zip(outer, inner, strict=True), 1):
        fit, hold = data.iloc[a], data.iloc[b]
        assignments.append({"fold": i, "seed": inner_seed, "development": partition(fit),
                            "evaluation": partition(hold),
                            "inner": [{"fold": j, "fit": partition(fit.iloc[x]), "validation": partition(fit.iloc[y])}
                                      for j, (x,y) in enumerate(splits, 1)]})
    hashes = {f: digest(ART / f) for f in ("development_features.csv", "test_features.csv",
                                           "development_manifest.csv", "test_manifest.csv", "acquisition_plan.json")}
    split = OUT / "split_manifest.json"
    write_json(split, {"seed": seed, "feature_hashes": hashes, "population": partition(data), "folds": assignments})
    holdout = tracker()
    if holdout.name == NAME:
        raise RuntimeError("Holdout and nested experiment identity must differ")
    experiment = mlflow.set_experiment(NAME)
    results = []
    for family, representation in SPECS:
        key = f"{family}_{representation}"
        result_file = OUT / f"{key}.json"
        if result_file.exists():
            results.append(json.loads(result_file.read_text()))
            continue
        with mlflow.start_run(run_name=f"{family} · {representation}") as handle:
            mlflow.set_tags({"split_sha256": digest(split), "data_plan_sha256": hashes["acquisition_plan.json"],
                             "holdout_experiment_id": holdout.experiment_id, "protocol": "exploratory nested grouped CV"})
            mlflow.log_params({"family": family, "representation": representation, "development_records": len(data),
                               "groups": data.group.nunique(), "outer_folds": 5, "inner_folds": 3})
            pred, result, search = evaluate(data, outer, inner, family, representation)
            file = OUT / f"{key}_oof.csv"
            pred.to_csv(file, index=False)
            tuning = OUT / f"{key}_tuning.json"
            write_json(tuning, search)
            result["run_id"] = handle.info.run_id
            result["prediction_sha256"] = digest(file)
            mlflow.log_metrics({k: v for k,v in result.items() if isinstance(v, (int,float))})
            if representation == "normalized":
                fig, ax = plt.subplots(figsize=(5.2,3.4))
                for label in CLASSES:
                    precision, recall, _ = precision_recall_curve(pred.actual == label, pred[label])
                    ax.plot(recall, precision, label=label)
                ax.set(xlabel="Recall", ylabel="Precision", xlim=(0,1), ylim=(0,1))
                ax.legend()
                fig.tight_layout()
                plot = OUT / f"{key}_precision_recall.png"
                fig.savefig(plot, dpi=150)
                plt.close(fig)
                mlflow.log_artifact(str(plot))
            write_json(result_file, result)
            for path in (file, tuning, result_file):
                mlflow.log_artifact(str(path))
            results.append(result)
        print(f"{key}: {result['macro_f1']:.4f}", flush=True)
    learning = learning_curve(data, outer)
    learn_file = OUT / "learning_curve.csv"
    learning.to_csv(learn_file, index=False)
    summary = learning.assign(training_size=np.where(learning.fit_fraction == 1, "All", learning.fit_groups.astype(str)))
    summary = summary.groupby(["training_size", "fold"]).macro_f1.mean().unstack()
    summary = summary.reindex(["8", "12", "16", "20", "All"]).dropna(how="all")
    fig, ax = plt.subplots(figsize=(6.4,3.6))
    ax.errorbar(range(len(summary)), summary.mean(axis=1), yerr=summary.std(axis=1), fmt="o-",
                color="#245b42", capsize=4)
    ax.set(xticks=range(len(summary)), xticklabels=summary.index, xlabel="Training accession groups",
           ylabel="Held-out macro-F1", ylim=(0,1))
    fig.tight_layout()
    figure = OUT / "learning_curve.png"
    fig.savefig(figure, dpi=170)
    plt.close(fig)
    with mlflow.start_run(run_name="Dataset utilization and nested study audit"):
        mlflow.log_params({"published": 40420, "labeled": 3923, "unlabeled": 36497, "eligible": 3325,
                           "retained": len(data), "labeled_pct": 100*3923/40420, "retained_labeled_pct": 100*len(data)/3923,
                           "retained_eligible_pct": 100*len(data)/3325, "outer_seed": seed, "holdout_fit": 1207,
                           "holdout_benchmark": 2104, "active_model": "wheatseedbelt-appearance-expanded/1"})
        mlflow.set_tags({"split_sha256": digest(split), **hashes})
        for path in (split, learn_file, figure):
            mlflow.log_artifact(str(path))
    mlflow.search_runs([experiment.experiment_id]).to_csv(OUT / "mlflow_runs.csv", index=False)
    write_json(OUT / "comparison.json", {"experiment_id": experiment.experiment_id, "models": results})


if __name__ == "__main__":
    run()
