"""Recompute the primary study's scores from its hash-bound prediction manifests."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix

ROOT = Path("artifacts/research")
LABELS = ["FDK", "Healthy", "Unhealthy"]
IDENTITY = ["sample_id", "group", "label"]


def main():
    cohort = pd.read_csv(ROOT / "cohort.csv")
    partitions = cohort.groupby("partition").agg(images=("sample_id", "size"), groups=("group", "nunique"))
    assert partitions.to_dict("index") == {
        "train": {"images": 1828, "groups": 17},
        "validation": {"images": 851, "groups": 9},
        "evaluation": {"images": 632, "groups": 6},
    }
    assert cohort.groupby("group").partition.nunique().eq(1).all()
    assert all(cohort[key].is_unique for key in ("sample_id", "raw_sha256", "png_sha256"))
    results = json.loads((ROOT / "evaluation.json").read_text())
    roles = json.loads((ROOT / "selection.json").read_text())
    ranks = {}
    cnn_stages = {}
    for arm, metrics in results.items():
        path = ROOT / "runs" / arm
        meta = json.loads((path / "completed.json").read_text())
        model = path / ("model.pt" if "architecture" in meta else "model.joblib")
        digest = sha256(model.read_bytes()).hexdigest()
        for partition in ("validation", "evaluation"):
            saved = pd.read_csv(path / (partition + ".csv"))
            expected = cohort.loc[cohort.partition == partition, IDENTITY].set_index("sample_id")
            keyed = saved[IDENTITY].set_index("sample_id")
            assert keyed.index.is_unique and set(keyed.index) == set(expected.index), (arm, partition)
            pd.testing.assert_frame_equal(keyed.sort_index(), expected.sort_index())
            assert saved[LABELS].ge(0).all().all() and saved[LABELS].le(1).all().all(), arm
            np.testing.assert_allclose(saved[LABELS].sum(axis=1), 1, atol=1e-5)
            y = saved.label
            prediction = saved[LABELS].idxmax(axis=1)
            report = classification_report(y, prediction, labels=LABELS, output_dict=True, zero_division=0)
            accuracy = accuracy_score(y, prediction)
            fdk_recall = report["FDK"]["recall"]
            macro_f1 = report["macro avg"]["f1-score"]
            if partition == "validation":
                ranks[arm] = (-macro_f1, -fdk_recall, -accuracy, model.stat().st_size)
                np.testing.assert_allclose([macro_f1, fdk_recall, accuracy],
                                           [meta["macro_f1"], meta["fdk_recall"], meta["accuracy"]])
                continue
            assert saved.model_sha256.eq(digest).all(), arm
            np.testing.assert_allclose([accuracy, macro_f1, report["weighted avg"]["f1-score"],
                                        balanced_accuracy_score(y, prediction), fdk_recall],
                                       [metrics[k] for k in ("accuracy", "macro_f1", "weighted_f1",
                                                             "balanced_accuracy", "fdk_recall")])
            np.testing.assert_array_equal(confusion_matrix(y, prediction, labels=LABELS), metrics["confusion"])
            for label in LABELS:
                np.testing.assert_allclose(list(report[label].values()),
                                           [metrics["class_report"][label][k] for k in report[label]])
            confidence = saved[LABELS].max(axis=1)
            accepted = confidence >= meta["manual_review_below"]
            np.testing.assert_allclose(accepted.mean(), metrics["coverage"])
            if accepted.any():
                np.testing.assert_allclose(accuracy_score(y[accepted], prediction[accepted]),
                                           metrics["accepted_accuracy"])
            else:
                assert metrics["accepted_accuracy"] is None
        if "architecture" in meta:
            curves = pd.read_csv(path / "curves.csv").set_index("epoch")
            selected = curves.loc[meta["best_epoch"]]
            np.testing.assert_allclose(selected.macro_f1, curves.macro_f1.max())
            cnn_stages[arm] = {"selected_epoch": meta["best_epoch"], "stage": selected.stage,
                               "final_block_macro_f1": float(curves.loc[curves.stage == "final_block", "macro_f1"].iloc[0])}
        print(f"{arm} {digest} accuracy={metrics['accuracy']:.6f} macro_f1={metrics['macro_f1']:.6f}")
    rank = sorted((arm for arm in ranks if arm != "background_control"), key=ranks.get)
    assert roles["order"] == rank and [roles["champion"], roles["challenger"]] == rank[:2]
    print(partitions.to_string())
    print(pd.crosstab(cohort.partition, cohort.label).to_string())
    print(json.dumps(cnn_stages, indent=2))
    print("Verified nine checkpoints, both partitions' predictions, validation ranking, class metrics and review coverage.")


if __name__ == "__main__":
    main()
