import io
import json
from pathlib import Path
import zipfile

from PIL import Image, ImageDraw
import numpy as np
import pandas as pd
import pytest

from scripts.acquire_wheatseedbelt import decode_member, select_samples
from src.v2.features import BACKGROUND, FEATURES, candidate_pairs, extract


def test_top_view_extractor_ignores_mirror():
    canvas = Image.new("RGB", (550, 375), "white")
    ImageDraw.Draw(canvas).ellipse((310, 125, 395, 260), fill=(165, 110, 70))
    reference = extract(canvas)
    ImageDraw.Draw(canvas).rectangle((20, 50, 200, 260), fill=(90, 50, 25))
    altered = extract(canvas)
    assert all(reference[name] == altered[name] for name in FEATURES + BACKGROUND)
    assert reference["full_phash"] != altered["full_phash"]
    assert reference["crop_phash"] == altered["crop_phash"]
    assert all(np.isfinite(reference[name]) for name in FEATURES)


def test_blank_image_is_rejected():
    with pytest.raises(ValueError, match="foreground"):
        extract(Image.new("RGB", (550, 375), "white"))


def test_planning_keeps_test_accessions_and_removes_overlaps():
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for split, packets in {
            "Train": ["117-T", "90-T"], "Valid": ["94-S"], "Test": ["117-S"],
        }.items():
            rows = ["PackageID,ImageID,Image,Label"]
            for packet in packets:
                path = f"{split}/FDK/{packet}/0123.npy"
                rows.append(f"belt1&{packet},{packet}&0123,{path},0")
                archive.writestr(path, b"demo")
            archive.writestr(f"{split}.csv", "\n".join(rows))
    with zipfile.ZipFile(raw) as archive:
        infos = {info.filename: info for info in archive.infolist()}
    metadata, selected, excluded = select_samples(infos, raw.getvalue())
    assert len(metadata) == 4
    assert excluded == {"shared_accession_prefix": 1}
    assert {(row["group"], row["split"]) for row in selected} == {
        ("117", "test"), ("90", "train"), ("94", "validation"),
    }
    assert decode_member(infos["Train/FDK/90-T/0123.npy"],
                         raw.getvalue()[infos["Train/FDK/90-T/0123.npy"].header_offset:]) == b"demo"


def test_duplicate_screen_does_not_compare_within_partition():
    frame = pd.DataFrame([
        {"sample_id": sample, "split": split, "label": "FDK", "crop_phash": "1", "full_phash": "2"}
        for sample, split in [("one", "train"), ("two", "train"), ("three", "test")]
    ])
    assert len(candidate_pairs(frame)) == 4


def test_real_manifest_leakage_if_data_available():
    path = Path("artifacts/v2/data_audit.json")
    if not path.exists():
        pytest.skip("Real acquisition audit has not completed at this checkout")
    audit = json.loads(path.read_text())
    values = [set(group) for group in audit["groups"].values()]
    assert sum(map(len, values)) == len(set.union(*values))
    assert audit["exact_duplicate_raw_images"] == 0


def test_mlflow_registry_loads_in_isolated_store(tmp_path):
    import mlflow
    from mlflow import MlflowClient
    from src.v2.experiment import CLASSES, model, tracker

    x = pd.DataFrame(np.ones((6, len(FEATURES))), columns=FEATURES)
    y = [label for label in CLASSES for _ in range(2)]
    fitted = model("majority", {}).fit(x, y)
    experiment = tracker(tmp_path)
    with mlflow.start_run(run_name="Synthetic registry test"):
        saved = mlflow.sklearn.log_model(fitted, "model", input_example=x.head(1))
    version = mlflow.register_model(saved.model_uri, "v2-test-only")
    client = MlflowClient()
    client.set_registered_model_alias("v2-test-only", "champion", version.version)
    loaded = mlflow.sklearn.load_model("models:/v2-test-only@champion")
    assert np.allclose(loaded.predict_proba(x), fitted.predict_proba(x))
    assert len(client.search_runs(experiment.experiment_id)) == 1


def test_grouped_folds_find_class_supported_allocation():
    from src.v2.experiment import CLASSES, grouped_folds
    records = [
        {"group": str(group), "label": label, **dict.fromkeys(FEATURES, 1.0)}
        for group in range(8)
        for label in (CLASSES if group < 5 else ["FDK", "Unhealthy"])
        for _ in range(4)
    ]
    train = pd.DataFrame(records)
    _, folds = grouped_folds(train)
    assert sum(len(hold) for _, hold in folds) == len(train)
    for fit, hold in folds:
        assert not set(train.iloc[fit].group) & set(train.iloc[hold].group)
        assert set(train.iloc[hold].label) == set(CLASSES)


def test_metrics_match_perfect_class_probabilities():
    from src.v2.experiment import CLASSES, metric_summary
    data = np.identity(len(CLASSES))
    result = metric_summary(CLASSES, data)
    for measure in ("macro_f1", "accuracy", "balanced_accuracy", "roc_auc_macro_ovr"):
        assert result[measure] == 1.0
    assert result["multiclass_log_loss"] < 1e-12
