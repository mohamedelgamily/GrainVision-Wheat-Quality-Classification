import io
from itertools import combinations
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import pytest

from scripts.acquire_wheatseedbelt import select_samples
from src.v2.expanded_experiment import COMPLEXITY, chosen, cross_group_candidates, folds, packet_intervals
from src.v2.expanded_features import SETS, direct_view, extract
from src.v2.features import CLASSES


def test_uncapped_join_retains_all_eligible():
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for split, packet, count in [("Train", "101-T", 18), ("Valid", "125-S", 1), ("Test", "125-T", 1)]:
            lines = ["PackageID,ImageID,Image,Label"]
            for i in range(count):
                name = f"{split}/Healthy/test_{i}.npy"
                z.writestr(name, b"test")
                lines.append(f"belt1&{packet},{split}-{i},{name},2")
            z.writestr(split + ".csv", "\n".join(lines))
    with zipfile.ZipFile(data) as z:
        infos = {r.filename: r for r in z.infolist()}
        _, capped, _ = select_samples(infos, data.getvalue())
        _, full, excluded = select_samples(infos, data.getvalue(), cap=None)
    assert len(capped) == 13
    assert len(full) == 19
    assert excluded == {"shared_accession_prefix": 1}


def synthetic_capture():
    img = Image.new("RGB", (550, 375), (205, 202, 193))
    d = ImageDraw.Draw(img)
    d.rectangle((207, 42, 215, 338), fill=(10, 10, 10))
    d.ellipse((145, 141, 189, 250), fill=(137, 102, 60))
    d.ellipse((229, 105, 303, 255), fill=(169, 123, 74))
    d.ellipse((280, 7, 343, 65), fill=(169, 123, 74))
    return img


def test_displaced_kernel_and_mirror_exclusion():
    img = synthetic_capture()
    _, mask, _, _ = direct_view(img)
    assert 6000 < int(mask.sum()) < 10000
    fields = extract(img)
    assert set().union(*map(set, SETS.values())).issubset(fields)
    update = ImageDraw.Draw(img)
    update.ellipse((112, 128, 190, 280), fill=(190, 100, 56))
    mirror_changed = extract(img)
    assert all(fields[column] == mirror_changed[column] for column in SETS["combined"])
    assert fields["full_phash"] != mirror_changed["full_phash"]


def test_reject_missing_kernel():
    with pytest.raises(ValueError, match="No plausible"):
        direct_view(Image.new("RGB", (550, 375), (205, 202, 198)))


def test_group_folds_have_class_support_and_exact_once_holdout():
    data = pd.DataFrame([{"group": str(i), "label": label} for i in range(12)
                         for label in CLASSES for _ in range(i % 4 + 1)])
    _, plan = folds(data, 4)
    assert sorted([i for _, b in plan for i in b]) == list(range(len(data)))
    for a, b in plan:
        train, held = data.iloc[a], data.iloc[b]
        assert set(train.group).isdisjoint(held.group)
        assert set(held.label) == set(CLASSES)
    assert all(set(data.iloc[a].group).isdisjoint(data.iloc[b].group)
               for a, b in combinations([hold for _, hold in plan], 2))


def test_model_preference_is_small_margin_only():
    forest = {"family": "forest", "macro_f1": .66}
    logistic = {"family": "logistic", "macro_f1": .65}
    assert chosen([forest, logistic], COMPLEXITY) == logistic
    assert chosen([{**forest, "macro_f1": .67}, logistic], COMPLEXITY)["family"] == "forest"


def test_cross_group_screen_ignores_identical_background_with_different_crop():
    rows = pd.DataFrame([
        {"sample_id": "a", "group": "1", "crop_phash": "0000000000000000", "full_phash": "0000000000000000"},
        {"sample_id": "b", "group": "2", "crop_phash": "0000000000000003", "full_phash": "0000000000000001"},
        {"sample_id": "c", "group": "3", "crop_phash": "7fffffff00000000", "full_phash": "0000000000000000"},
    ])
    assert [(r["left"], r["right"]) for r in cross_group_candidates(rows)] == [("a", "b")]


def test_paired_cluster_bootstrap_is_deterministic_and_accounts_for_labels():
    rows = pd.DataFrame([{"sample_id": f"{i}:{j}", "group": str(i), "actual": label, "predicted": label}
                         for i in range(5) for j, label in enumerate(CLASSES)])
    modified = rows.copy()
    modified.loc[modified.actual == "Healthy", "predicted"] = "FDK"
    roles = {"champion": rows, "challenger": modified}
    result = packet_intervals(roles, 50)
    assert result == packet_intervals(roles, 50)
    assert result["per_role"]["champion"]["macro_f1"] == [1, 1]
    assert result["challenger_minus_champion_macro_f1"][1] < 0
