"""Direct-view segmentation and fixed image descriptors for the WheatSeedBelt study."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

from . import features as base

ROOT = Path(".v2/expanded-study")
ART = Path("artifacts/expanded")
SHAPE = base.FEATURES[:8]
COLOR = base.FEATURES[8:15]
TEXTURE = base.FEATURES[15:]
NORMALIZED = ["red_chromaticity", "blue_chromaticity", "relative_chroma_iqr",
              "relative_lightness_iqr", "relative_gradient_median", "relative_gradient_p90",
              "relative_local_contrast"]
CAPTURE = ["roi_center_x", "roi_center_y", "roi_boundary_x"]
SETS = {
    "background": base.BACKGROUND,
    "position": CAPTURE,
    "shape": SHAPE,
    "color": COLOR,
    "texture": TEXTURE,
    "combined": base.FEATURES,
    "normalized": SHAPE + NORMALIZED,
}
FIELDS = ("sample_id", "member", "packet", "group", "split", "label", "belt")


def view_geometry(rgb):
    """Locate the dark vertical mirror rim in the camera's central bands."""
    light = np.asarray(rgb, dtype=np.float32).mean(axis=2)
    columns = np.median(light[96:285, 178:239], axis=0)
    smoothed = ndi.gaussian_filter1d(columns, 1.6)
    rim = 178 + int(smoothed.argmin())
    # The lower bound excludes the mirror even if the dark response is ambiguous.
    return max(212, rim + 6), 506


def direct_view(image, method="adaptive"):
    rgb = np.asarray(image.convert("RGB"))
    if rgb.shape != (375, 550, 3):
        raise ValueError(f"Expected 550 × 375 RGB, received {rgb.shape}")
    left, right = view_geometry(rgb)
    top, bottom = 3, 372
    view = rgb[top:bottom, left:right]
    pixels = view.astype(np.float32)
    chroma = (pixels[:, :, 0] + pixels[:, :, 1]) / 2 - pixels[:, :, 2]
    if method == "adaptive":
        local_floor = ndi.gaussian_filter1d(np.quantile(chroma, 0.25, axis=0), 4)
        lift = np.clip(chroma - local_floor[None, :], 0, 255)
        threshold = float(np.clip(base.otsu(lift), 9, 28))
        proposed = (lift > threshold) & (chroma > 11)
    elif method == "wide_otsu":
        yellow = np.clip(chroma, 0, 255)
        proposed = yellow > max(12, base.otsu(yellow))
    else:
        raise ValueError(f"Unknown method {method}")
    components, _ = ndi.label(ndi.binary_opening(proposed, iterations=2))
    areas = np.bincount(components.ravel())
    candidates = []
    for number, bounds in enumerate(ndi.find_objects(components), 1):
        if bounds is None or not 300 <= areas[number] <= 23000:
            continue
        y, x = bounds
        height, width = y.stop - y.start, x.stop - x.start
        if not 13 <= min(height, width) or not 35 <= max(height, width):
            continue
        center_y = (y.start + y.stop) / 2 + top
        center_x = (x.start + x.stop) / 2 + left
        if not 90 < center_y < 308 or not left + 10 < center_x < 490:
            continue
        distance = abs(center_y - 208) / 80 + abs(center_x - 361) / 290
        fill = areas[number] / (height * width)
        score = np.log(areas[number]) - 2.15 * distance + 0.55 * fill
        candidates.append((score, number, bounds))
    if not candidates:
        raise ValueError("No plausible direct-view kernel")
    _, number, bounds = max(candidates, key=lambda row: row[0])
    if any(region.start < 3 or region.stop > length - 3 for region, length in zip(bounds, view.shape)):
        raise ValueError("Selected kernel touches the direct-view boundary")
    mask = ndi.binary_fill_holes(ndi.binary_closing(components == number, iterations=3))
    if method == "adaptive":
        # Recover dark tips attached to the seed without admitting disconnected belt shadows.
        luminance = pixels.mean(axis=2)
        column_belt = ndi.gaussian_filter1d(np.quantile(luminance, 0.76, axis=0), 3)
        possible = (column_belt[None, :] - luminance > 25) & (chroma > 8)
        margin = ndi.binary_dilation(mask, iterations=6)
        grown = ndi.binary_propagation(mask, mask=mask | (margin & possible))
        if grown.sum() <= 1.18 * mask.sum():
            mask = ndi.binary_fill_holes(ndi.binary_closing(grown, iterations=2))
    coordinates = np.argwhere(mask)
    if np.any(coordinates.min(axis=0) < 2) or np.any(coordinates.max(axis=0) > np.asarray(mask.shape) - 3):
        raise ValueError("Segmentation is clipped at the direct-view boundary")
    interior = ndi.binary_erosion(mask, iterations=2)
    coords = np.argwhere(mask)
    if interior.sum() < 200 or len(coords) > 24000:
        raise ValueError("Foreground area outside the quality limits")
    return view, mask, interior, chroma


def extract(image, method="adaptive"):
    geometry = direct_view(image, method)
    result = base.extract(image, segment=lambda _: geometry)
    # Foreground-only ratios supply an alternative to absolute illumination features.
    total = sum(result[k] for k in ("red_median", "green_median", "blue_median"))
    luminance = max(result["lightness_median"], 1.0)
    result.update(zip(NORMALIZED, [
        result["red_median"] / max(total, 1.0), result["blue_median"] / max(total, 1.0),
        *(result[name] / luminance for name in ("yellow_chroma_iqr", "lightness_iqr",
                                                "gradient_median", "gradient_p90", "local_contrast")),
    ]))
    _, mask, _, _ = geometry
    offset, _ = view_geometry(np.asarray(image.convert("RGB")))
    y, x = np.nonzero(mask)
    result.update(zip(CAPTURE, (float(x.mean() + offset), float(y.mean() + 3), float(offset))))
    for name in (*base.FEATURES, *base.BACKGROUND, *NORMALIZED, *CAPTURE):
        if not np.isfinite(result[name]):
            raise ValueError(f"Invalid non-finite feature {name}")
    return result


def verified_rows(root, scope):
    plan = json.loads((root / "plan.json").read_text())
    active = [row for row in plan if (row["split"] == "test") == (scope == "test")]
    rows = []
    for row in active:
        stem = sha256(row["sample_id"].encode()).hexdigest()[:24]
        path = root / "images" / f"{stem}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing capture receipt {row['sample_id']}")
        receipt = json.loads(path.read_text())
        if any(row[field] != receipt.get(field) for field in FIELDS):
            raise ValueError(f"Frozen metadata differs for {row['sample_id']}")
        image = root / "images" / f"{stem}.png"
        if receipt.get("image") != image.name or sha256(image.read_bytes()).hexdigest() != receipt.get("png_sha256"):
            raise ValueError(f"PNG checksum mismatch for {row['sample_id']}")
        if not re.fullmatch(r"[0-9a-f]{64}", receipt.get("raw_sha256", "")):
            raise ValueError(f"Invalid source checksum for {row['sample_id']}")
        rows.append((receipt, image))
    if len({receipt["raw_sha256"] for receipt, _ in rows}) != len(rows):
        raise ValueError(f"Duplicate original captures inside {scope}")
    return rows


def audit(root=ROOT, output=ART, scope="development"):
    if scope not in {"development", "test"}:
        raise ValueError(scope)
    freeze = json.loads((output / "preprocessing_freeze.json").read_text())
    if freeze["feature_source_sha256"] != sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("Source changed after the segmentation freeze")
    if scope == "test" and not (output / "frozen_selection.json").exists():
        raise ValueError("Freeze the model selection before inspecting benchmark images")
    rows = verified_rows(root, scope)

    def process(pair):
        row, path = pair
        try:
            with Image.open(path) as image:
                return {**row, **extract(image, freeze["method"])}, None
        except ValueError as error:
            return None, {**row, "reason": str(error)}

    with ThreadPoolExecutor(max_workers=3) as pool:
        checked = list(pool.map(process, rows))
    retained = pd.DataFrame([result for result, _ in checked if result]).sort_values("sample_id")
    rejected = [reason for _, reason in checked if reason]
    if min(Counter(retained.label).get(label, 0) for label in base.CLASSES) < 20:
        raise ValueError("Insufficient accepted class support")
    retained.insert(0, "cohort", scope)
    retained.to_csv(output / f"{scope}_features.csv", index=False)
    inputs = pd.DataFrame([row for row, _ in rows])
    inputs["accepted"] = inputs.sample_id.isin(retained.sample_id)
    reason_by_id = {row["sample_id"]: row["reason"] for row in rejected}
    inputs["reason"] = inputs.sample_id.map(reason_by_id).fillna("Accepted")
    inputs.to_csv(output / f"{scope}_manifest.csv", index=False)
    dimensions = ["split", "label", "packet", "group", "belt", "reason", "accepted"]
    inputs.groupby(dimensions, dropna=False).size().rename("records").reset_index().to_csv(
        output / f"{scope}_coverage.csv", index=False
    )
    summary = {"eligible": len(rows), "retained": len(retained), "excluded": len(rejected),
               "groups": sorted(set(retained.group)), "labels": dict(Counter(retained.label)),
               "reasons": dict(Counter(row["reason"] for row in rejected))}
    (output / f"{scope}_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(scope, summary)
    return retained


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=["development", "test"])
    audit(scope=parser.parse_args().scope)
