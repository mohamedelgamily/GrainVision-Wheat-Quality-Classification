"""Probability-space SHAP for the frozen WheatSeedBelt classifier."""
import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr

from .expanded_experiment import CLASSES, REGISTRY, SEED, plt, read_features, tracker, write_json
from .expanded_features import ART, extract
from .explain import permutation


def explain(output=ART):
    run_group = tracker()
    model = mlflow.sklearn.load_model(f"models:/{REGISTRY}@champion")
    freeze = json.loads((output / "frozen_selection.json").read_text())
    cols = freeze["features"]
    train = read_features(output / "development_features.csv")[cols]
    test = read_features(output / "test_features.csv").set_index("sample_id")
    predictions = pd.read_csv(output / "champion_predictions.csv").set_index("sample_id")
    confidence = predictions[CLASSES].max(axis=1)
    correct = predictions.actual == predictions.predicted
    examples = {"correct": confidence[correct].idxmax() if correct.any() else None,
                "incorrect": confidence[~correct].idxmax() if (~correct).any() else None,
                "uncertain": confidence.idxmin()}
    global_ids = predictions.groupby("actual").sample(n=12, random_state=SEED).index.tolist()
    ids = list(dict.fromkeys(global_ids + [v for v in examples.values() if v is not None]))
    values = test.loc[ids, cols]
    first = train.sample(n=20, random_state=SEED)
    alternate = train.sample(n=20, random_state=SEED + 1)
    primary = permutation(model, values, first, SEED, cols)
    second = permutation(model, values.loc[global_ids], alternate, SEED + 1, cols)
    probability = model.predict_proba(values)
    error = float(np.abs(primary.base_values + primary.values.sum(axis=1) - probability).max())
    if error > 1e-5:
        raise ValueError(f"Probability reconstruction failed: {error}")
    n = len(global_ids)
    global_by_class = pd.DataFrame(np.abs(primary.values[:n]).mean(axis=0), index=cols, columns=CLASSES)
    global_by_class["overall"] = global_by_class.mean(axis=1)
    global_by_class.to_csv(output / "shap_global_importance.csv")
    stability = float(spearmanr(global_by_class.overall, np.abs(second.values).mean(axis=(0, 2))).statistic)
    global_by_class.nlargest(9, "overall").iloc[::-1][CLASSES].plot.barh(figsize=(8, 5))
    plt.xlabel("Mean absolute probability contribution")
    plt.tight_layout()
    plt.savefig(output / "shap_global.png", dpi=160)
    plt.close()
    local = []
    for kind, sample_id in examples.items():
        if sample_id is None:
            continue
        row = predictions.loc[sample_id]
        c = CLASSES.index(row.predicted)
        score = pd.Series(primary.values[ids.index(sample_id), :, c], index=cols)
        top = score.loc[score.abs().nlargest(8).index[::-1]]
        top.plot.barh(color=np.where(top >= 0, "#2d684e", "#9c5344"))
        plt.xlabel(f"Contribution to {row.predicted} probability")
        plt.title(f"{kind.title()} example")
        plt.tight_layout()
        plt.savefig(output / f"shap_{kind}.png", dpi=160)
        plt.close()
        local.extend({"case": kind, "sample_id": sample_id, "actual": row.actual,
                      "predicted": row.predicted, "feature": key, "contribution": float(value)}
                     for key, value in score.items())
    pd.DataFrame(local).to_csv(output / "shap_local.csv", index=False)
    rng = np.random.default_rng(SEED)
    median = first.median().to_numpy()
    effects = []
    for i, row in enumerate(values.loc[global_ids].to_numpy()):
        cls = probability[i].argmax()
        top = np.argsort(primary.values[i, :, cls])[-3:]
        random = rng.choice(len(cols), 3, replace=False)
        perturbation = np.repeat(row[np.newaxis, :], 2, axis=0)
        perturbation[0, top] = median[top]
        perturbation[1, random] = median[random]
        changed = model.predict_proba(pd.DataFrame(perturbation, columns=cols))[:, cls]
        effects.append(probability[i, cls] - changed)
    summary = {"global_sample_size": n, "maximum_additivity_error": error,
               "alternate_background_global_spearman": stability,
               "mean_probability_drop_top_vs_random": np.mean(effects, axis=0).tolist(), "examples": examples}
    with mlflow.start_run(run_name="Champion permutation SHAP diagnostics") as run:
        summary["run_id"] = run.info.run_id
        write_json(output / "shap_checks.json", summary)
        mlflow.log_metrics({"additivity_error": error, "alternate_background_spearman": stability})
        for path in output.glob("shap_*"):
            mlflow.log_artifact(str(path))
    mlflow.search_runs([run_group.experiment_id]).to_csv(output / "mlflow_runs.csv", index=False)
    print(json.dumps(summary, indent=2))


def infer(path, output=ART):
    tracker()
    with Image.open(path) as image:
        settings = json.loads((output / "preprocessing_freeze.json").read_text())
        values = extract(image.resize((550, 375), Image.Resampling.LANCZOS), settings["method"])
    freeze = json.loads((output / "frozen_selection.json").read_text())
    cols = freeze["features"]
    x = pd.DataFrame([{key: values[key] for key in cols}])
    model = mlflow.sklearn.load_model(f"models:/{REGISTRY}@champion")
    probabilities = model.predict_proba(x)[0]
    y = CLASSES[int(probabilities.argmax())]
    print(json.dumps({"label": y, "probabilities": dict(zip(CLASSES, probabilities.tolist()))}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    infer(args.image) if args.image else explain()
