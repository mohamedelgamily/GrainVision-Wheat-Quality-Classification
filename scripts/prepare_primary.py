"""Build the retrospective cohort and private paired RGB/mask crops."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.v2.expanded_features import direct_view

ART = Path("artifacts/research")
SIZE = 96


def crop(image):
    view, mask, _, _ = direct_view(image)
    y, x = np.nonzero(mask)
    side = int(np.ceil(max(np.ptp(x) + 1, np.ptp(y) + 1) * 1.3))
    left = int((x.min() + x.max() - side) // 2)
    top = int((y.min() + y.max() - side) // 2)
    box = (left, top, left + side, top + side)
    rgb = Image.fromarray(view).crop(box).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    binary = Image.fromarray(mask).crop(box).resize((SIZE, SIZE), Image.Resampling.NEAREST)
    return np.asarray(rgb), np.asarray(binary)


def main(cache):
    f = json.loads(Path("artifacts/nested/split_manifest.json").read_text())["folds"][0]
    splits = {"train": f["inner"][0]["fit"], "validation": f["inner"][0]["validation"],
              "evaluation": f["evaluation"]}
    frames = [pd.read_csv(Path("artifacts/expanded") / (s + "_features.csv"))
              for s in ("development", "test")]
    df = pd.concat(frames, ignore_index=True).sort_values("sample_id").reset_index(drop=True)
    assert len(df) == 3311 and all(df[c].is_unique for c in ("sample_id", "png_sha256", "raw_sha256"))
    groups = {}
    for split, details in splits.items():
        for group in details["groups"]:
            assert group not in groups
            groups[group] = split
    df["partition"] = df.group.astype(str).map(groups)
    for split, details in splits.items():
        assert df[df.partition == split].label.value_counts().to_dict() == details["classes"]
    df.to_csv(ART / "cohort.csv", index=False)
    print(df.groupby(["partition","label"]).size(), flush=True)
    destination = Path("private/crops")
    destination.mkdir(parents=True,exist_ok=True)
    example_names = {r["image"] for r in json.loads((ART/"examples.json").read_text())}
    for row in df.itertuples():
        path = cache / row.image
        if hashlib.sha256(path.read_bytes()).hexdigest() != row.png_sha256:
            raise ValueError(row.sample_id)
        if row.image in example_names:
            folder = Path("private/examples")
            folder.mkdir(parents=True,exist_ok=True)
            (folder/row.image).write_bytes(path.read_bytes())
        out = destination / (row.image + ".npz")
        if not out.exists():
            with Image.open(path) as im:
                rgb, mask = crop(im)
            np.savez_compressed(out, rgb=rgb, mask=mask)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    main(parser.parse_args().cache)
