"""Explain registered model probabilities with permutation SHAP on image-derived features."""
import argparse
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
import shap

from .experiment import ARTIFACTS, CLASSES, FEATURES, REGISTRY, SEED, tracker, write_json, plt
from .features import extract


def permutation(classifier, examples, background, seed, columns=FEATURES):
    def probability(array):
        return classifier.predict_proba(pd.DataFrame(array, columns=columns))

    explainer = shap.Explainer(probability, background, algorithm="permutation", seed=seed,
                              feature_names=columns, output_names=CLASSES)
    return explainer(examples, max_evals=4 * len(columns) + 2, silent=True)


def explain(output=ARTIFACTS):
    experiment = tracker()
    classifier = mlflow.sklearn.load_model(f"models:/{REGISTRY}@champion")
    data = pd.read_csv(output / "feature_manifest.csv").set_index("sample_id")
    predicted = pd.read_csv(output / "champion_predictions.csv").set_index("sample_id")
    training = data.loc[data.split == "train", FEATURES]
    background = training.sample(n=min(16, len(training)), random_state=SEED)
    alternative = training.sample(n=min(16, len(training)), random_state=SEED + 1)
    sample = predicted.groupby("actual", group_keys=False).sample(12, random_state=SEED).index
    typical = predicted.assign(confidence=predicted[CLASSES].max(axis=1))
    correct = typical.loc[typical.actual == typical.predicted]
    wrong = typical.loc[typical.actual != typical.predicted]
    exemplars = {
        "correct": correct.confidence.idxmax() if len(correct) else None,
        "incorrect": wrong.confidence.idxmax() if len(wrong) else None,
        "uncertain": typical.confidence.idxmin(),
    }
    rows = data.loc[list(dict.fromkeys([*sample, *(v for v in exemplars.values() if v)])), FEATURES]

    def probability(array):
        return classifier.predict_proba(pd.DataFrame(array, columns=FEATURES))

    original = permutation(classifier, rows, background, SEED)
    repeated = permutation(classifier, rows.loc[sample], alternative, SEED + 1)
    n = len(sample)
    mean_abs = np.abs(original.values[:n]).mean(axis=(0, 2))
    other = np.abs(repeated.values).mean(axis=(0, 2))
    additivity = float(np.abs(original.base_values + original.values.sum(axis=1) -
                              probability(rows)).max())
    if additivity > 1e-5:
        raise ValueError(f"SHAP probability additivity failed: {additivity}")
    importance = pd.DataFrame(np.abs(original.values[:n]).mean(axis=0), columns=CLASSES, index=FEATURES)
    importance["overall"] = mean_abs
    importance.to_csv(output / "shap_global_importance.csv")
    importance.nlargest(9, "overall")[CLASSES].sort_values(CLASSES[0]).plot.barh(figsize=(9, 6))
    plt.xlabel("Mean absolute probability attribution")
    plt.tight_layout()
    plt.savefig(output / "shap_global.png", dpi=170)
    plt.close()
    local = []
    for name, sample_id in exemplars.items():
        if sample_id is None:
            continue
        klass = predicted.loc[sample_id, "predicted"]
        col = CLASSES.index(klass)
        index = rows.index.get_loc(sample_id)
        values = pd.Series(original.values[index, :, col], index=FEATURES)
        shown = values.loc[values.abs().nlargest(8).index[::-1]]
        shown.plot.barh(color=np.where(shown > 0, "#397055", "#9d5047"), figsize=(8, 4))
        plt.xlabel(f"Contribution to {klass} probability")
        plt.title(f"{name.title()} example · prediction {klass}")
        plt.tight_layout()
        plt.savefig(output / f"shap_{name}.png", dpi=160)
        plt.close()
        for feature, contribution in values.items():
            local.append({"example": name, "sample_id": sample_id, "feature": feature,
                          "actual": predicted.loc[sample_id, "actual"], "predicted": klass,
                          "contribution": contribution, "value": rows.loc[sample_id, feature]})
    pd.DataFrame(local).to_csv(output / "shap_local.csv", index=False)
    rng = np.random.default_rng(SEED)
    drops = []
    reference = background.median()
    for i, (_, row) in enumerate(rows.iloc[:n].iterrows()):
        p = probability([row.to_numpy()])[0]
        klass = p.argmax()
        top = np.argsort(original.values[i, :, klass])[-3:]
        random = rng.choice(len(FEATURES), 3, replace=False)
        masked = [row.to_numpy().copy(), row.to_numpy().copy()]
        for v, cols in zip(masked, (top, random)):
            v[cols] = reference.to_numpy()[cols]
        effects = p[klass] - probability(masked)[:, klass]
        drops.append(effects.tolist())
    summary = {"global_sample_size": n, "maximum_additivity_error": additivity,
               "alternate_background_global_spearman": float(spearmanr(mean_abs, other).statistic),
               "mean_probability_drop_top_vs_random": np.mean(drops, axis=0).tolist(),
               "examples": exemplars}
    write_json(output / "shap_checks.json", summary)
    with mlflow.start_run(run_name="Champion permutation SHAP diagnostics"):
        mlflow.log_metrics({k: v for k, v in summary.items() if isinstance(v, (int, float))})
        for pattern in ("shap_*.png", "shap_*.csv", "shap_checks.json"):
            for path in output.glob(pattern):
                mlflow.log_artifact(str(path))
    mlflow.search_runs([experiment.experiment_id]).to_csv(output / "mlflow_runs.csv", index=False)
    print(summary)


def inference(path, explain_prediction=False):
    tracker()
    classifier = mlflow.sklearn.load_model(f"models:/{REGISTRY}@champion")
    with Image.open(path) as image:
        values = extract(image.convert("RGB").resize((550, 375), Image.Resampling.LANCZOS))
    features = pd.DataFrame([[values[key] for key in FEATURES]], columns=FEATURES)
    probability = classifier.predict_proba(features)[0]
    result = {"prediction": str(classifier.predict(features)[0]),
              "probabilities": dict(zip(map(str, classifier.classes_), map(float, probability)))}
    if explain_prediction:
        data = pd.read_csv(ARTIFACTS / "feature_manifest.csv")
        training = data.loc[data.split == "train", FEATURES]
        background = training.sample(n=min(16, len(training)), random_state=SEED)
        explanation = permutation(classifier, features, background, SEED)
        label_index = CLASSES.index(result["prediction"])
        weights = pd.Series(explanation.values[0, :, label_index], index=FEATURES)
        top = weights.loc[weights.abs().nlargest(6).index]
        result["explained_probability"] = result["prediction"]
        result["background_probability"] = float(explanation.base_values[0, label_index])
        result["top_probability_contributions"] = top.to_dict()
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--explain", action="store_true", help="Explain the demo image from a training background")
    args = parser.parse_args()
    inference(args.image, args.explain) if args.image else explain()
