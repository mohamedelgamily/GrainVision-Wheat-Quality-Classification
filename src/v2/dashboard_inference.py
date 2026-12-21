"""Image validation and inference through the immutable packet-holdout champion."""
import io
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from .expanded_experiment import ART, CLASSES, ROOT, digest
from .expanded_features import direct_view, extract
from .explain import permutation

NESTED = Path("artifacts/nested")
MAX_FILE_BYTES = 12 * 1024 * 1024
FORMATS = {"JPEG", "PNG", "TIFF", "WEBP"}
DISPLAY = {"Healthy": "Healthy appearance", "Unhealthy": "Unhealthy appearance",
           "FDK": "Fusarium-damaged appearance"}


def read_json(path):
    return json.loads(path.read_text())


def decode(data):
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("Choose an image smaller than 12 MiB.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in FORMATS:
                raise ValueError("Use a PNG, JPEG, TIFF or WebP capture.")
            w, h = image.size
            if w < 320 or h < 200 or w*h > 16_000_000 or not 1.20 <= w/h <= 1.8:
                raise ValueError("Use a landscape WheatSeedBelt-style capture with a 1.2–1.8 width-to-height ratio.")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Use a single-frame kernel capture.")
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("The image could not be decoded.") from error


def load_model(path):
    final = read_json(ART / "final_results.json")
    freeze = read_json(ART / "frozen_selection.json")
    if not path.is_file():
        raise FileNotFoundError("Champion files are missing. Restore the submitted native runtime.")
    if digest(path) != final["champion"]["native_sha256"]:
        raise ValueError("The model checksum differs from the published holdout lineage.")
    model = joblib.load(path)
    if list(model.feature_names_in_) != freeze["features"] or list(model.classes_) != CLASSES:
        raise ValueError("The fitted model schema differs from its frozen manifest.")
    return model, freeze["features"]


def model_path():
    live = ROOT / "runtime" / "models" / "champion.joblib"
    return live if live.is_file() else Path("native_runtime/models/champion.joblib")


def analyze(image, model, columns):
    start = perf_counter()
    image = image.resize((550,375), Image.Resampling.LANCZOS)
    method = read_json(ART / "preprocessing_freeze.json")["method"]
    view, mask, _, _ = direct_view(image, method)
    y,x = np.nonzero(mask)
    crop = Image.fromarray(view[y.min():y.max()+1, x.min():x.max()+1])
    isolated = Image.fromarray(np.where(mask[:,:,None], view, 248).astype("uint8"))
    try:
        features = extract(image, method)
        values = pd.DataFrame([{name: features[name] for name in columns}], columns=columns)
    except KeyError as error:
        raise ValueError(f"Required model descriptor is absent: {error}") from error
    scores = model.predict_proba(values)[0]
    if not np.isfinite(scores).all() or not np.isclose(scores.sum(), 1):
        raise ValueError("The model returned invalid scores.")
    return {"values": values, "label": CLASSES[int(scores.argmax())], "scores": dict(zip(CLASSES, scores.tolist())),
            "view": Image.fromarray(view), "crop": crop, "mask": Image.fromarray(mask.astype("uint8")*255),
            "foreground": isolated, "latency_ms": (perf_counter()-start)*1000}


def explain_current(model, values, label):
    background = pd.read_csv(NESTED / "deployment_reference.csv")
    cols = list(values.columns)
    if list(background.columns) != cols:
        raise ValueError("Explanation reference schema differs from the model.")
    out = permutation(model, values, background, 42, cols)
    target = CLASSES.index(label)
    base = float(out.base_values[0,target])
    contributions = pd.Series(out.values[0,:,target], index=cols)
    expected = float(model.predict_proba(values)[0,target])
    if not np.isclose(base+contributions.sum(), expected, atol=1e-6):
        raise ValueError("SHAP failed to reconstruct this prediction.")
    return base, contributions


def image_for_demo(sample):
    path = ROOT / "images" / sample["image"]
    if not path.is_file():
        raise FileNotFoundError("This example requires the verified local WheatSeedBelt image cache.")
    payload = path.read_bytes()
    if digest(path) != sample["png_sha256"]:
        raise ValueError("The demonstration image checksum has changed.")
    return payload
