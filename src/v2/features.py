"""Fixed, per-image extraction of top-view wheat morphology, color and texture."""
from itertools import combinations
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from scipy.fft import dctn
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist

FEATURES = [
    "area_px", "extent", "perimeter_px", "circularity", "solidity",
    "axis_ratio", "major_spread_px", "minor_spread_px",
    "red_median", "green_median", "blue_median", "yellow_chroma_median",
    "yellow_chroma_iqr", "lightness_median", "lightness_iqr",
    "gradient_median", "gradient_p90", "local_contrast",
]
BACKGROUND = ["background_red", "background_green", "background_blue", "background_iqr"]
ROOT = Path(".v2")
ARTIFACTS = Path("artifacts/v2")
CLASSES = ["FDK", "Healthy", "Unhealthy"]


def otsu(values):
    """Find a per-image threshold from an 8-bit histogram."""
    hist = np.bincount(values.astype(np.uint8).ravel(), minlength=256)
    count = np.cumsum(hist, dtype=float)
    weighted = np.cumsum(hist * np.arange(256), dtype=float)
    total = count[-1]
    valid = (count > 0) & (count < total)
    score = np.zeros(256)
    score[valid] = (weighted[-1] * count[valid] - weighted[valid] * total) ** 2 / (
        count[valid] * (total - count[valid])
    )
    return int(score.argmax())


def top_view(image):
    """Use the direct view at right; the mirror on the left shows the same kernel."""
    rgb = np.asarray(image.convert("RGB"))
    if rgb.shape != (375, 550, 3):
        raise ValueError(f"Expected a 550 × 375 RGB image, got shape {rgb.shape}")
    view = rgb[37:338, 267:494]
    pixels = view.astype(float)
    chroma = (pixels[:, :, 0] + pixels[:, :, 1]) / 2 - pixels[:, :, 2]
    yellow = np.clip(chroma, 0, 255)
    proposed = yellow > max(12, otsu(yellow))
    components, _ = ndi.label(ndi.binary_opening(proposed, iterations=2))
    areas = np.bincount(components.ravel())
    areas[0] = 0
    if areas.max() < 180:
        raise ValueError("No sufficiently large top-view foreground component")
    mask = ndi.binary_fill_holes(ndi.binary_closing(components == areas.argmax(), iterations=2))
    interior = ndi.binary_erosion(mask, iterations=2)
    coords = np.argwhere(mask)
    if interior.sum() < 120 or len(coords) > 24000:
        raise ValueError("Foreground component falls outside the fixed size limits")
    if np.any(coords.min(axis=0) < 4) or np.any(coords.max(axis=0) > np.array(mask.shape) - 5):
        raise ValueError("Top-view foreground touches the image crop boundary")
    return view, mask, interior, chroma


def perceptual_hash(image):
    grayscale = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    low = dctn(np.asarray(grayscale, dtype=float), norm="ortho")[:8, :8].ravel()[1:]
    bits = low > np.median(low)
    return f"{sum(int(bit) << j for j, bit in enumerate(bits)):016x}"


def extract(image, *, segment=top_view):
    view, mask, interior, chroma = segment(image)
    image_pixels = view.astype(float)
    contour = mask & ~ndi.binary_erosion(mask)
    coords = np.argwhere(mask)
    hull = ConvexHull(coords)
    box = coords.max(axis=0) - coords.min(axis=0) + 1
    eigenvalues = np.linalg.eigvalsh(np.cov(coords, rowvar=False))
    minor, major = np.sqrt(np.maximum(eigenvalues, 1e-6))
    area, perimeter = int(mask.sum()), int(contour.sum())
    light = image_pixels @ np.array([0.2126, 0.7152, 0.0722])
    gradient = np.hypot(*np.gradient(light))[interior]
    light_int = light[interior]
    yellow = chroma[interior]
    iqr = lambda value: float(np.subtract(*np.percentile(value, [75, 25])))
    background = image_pixels[~ndi.binary_dilation(mask, iterations=6)]
    values = [
        area, area / np.prod(box), perimeter, 4 * np.pi * area / perimeter**2,
        area / (hull.volume + hull.area / 2 + 1), major / minor, major, minor,
        *np.median(image_pixels[interior], axis=0), np.median(yellow), iqr(yellow),
        np.median(light_int), iqr(light_int), np.median(gradient), np.percentile(gradient, 90),
        np.mean(np.abs(light - ndi.gaussian_filter(light, 1.25))[interior]),
    ]
    values_bg = [*np.median(background, axis=0), iqr(background.mean(axis=1))]
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    isolated = np.where(mask[:, :, None], view, 255).astype(np.uint8)
    crop = Image.fromarray(isolated[y0:y1, x0:x1])
    return {**dict(zip(FEATURES, map(float, values))),
            **dict(zip(BACKGROUND, map(float, values_bg))),
            "full_phash": perceptual_hash(image), "crop_phash": perceptual_hash(crop)}


def candidate_pairs(frame):
    """Screen cross-partition pairs with similar foreground and full-frame pHashes."""
    results = []
    for (left, a), (right, b) in combinations(frame.groupby("split"), 2):
        for column in ("crop_phash", "full_phash"):
            def as_bits(values):
                return np.array([[(int(value, 16) >> j) & 1 for j in range(63)] for value in values])
            distances = cdist(as_bits(a[column]), as_bits(b[column]), metric="hamming") * 63
            for i, j in np.argwhere(distances <= (3 if column == "crop_phash" else 1)):
                r, s = a.iloc[i], b.iloc[j]
                if column == "full_phash" and (int(r.crop_phash, 16) ^ int(s.crop_phash, 16)).bit_count() > 8:
                    continue
                results.append({"left": r.sample_id, "right": s.sample_id, "left_split": left,
                                "right_split": right, "left_label": r.label, "right_label": s.label,
                                "hash": column, "distance": int(round(distances[i, j]))})
    return results


def audit(data=ROOT / "data", output=ARTIFACTS):
    plan = json.loads((data / "wheatseedbelt-selection.json").read_text())
    paths = sorted((data / "wheatseedbelt").glob("*.json"))
    planned = {row["sample_id"]: row for row in plan}
    records = [json.loads(path.read_text()) for path in paths]
    acquired = {row["sample_id"] for row in records}
    if planned.keys() != acquired or len(records) != len(planned):
        raise ValueError(f"Acquisition incomplete. Verified receipts {len(acquired)}/{len(planned)}")
    metadata_fields = ("sample_id", "member", "packet", "group", "split", "label", "belt")
    raw_hashes = set()
    rows, invalid = [], []
    for row in records:
        expected = planned[row["sample_id"]]
        if any(row[key] != expected[key] for key in metadata_fields):
            raise ValueError(f"Receipt differs from the frozen manifest: {row['sample_id']}")
        if row["raw_sha256"] in raw_hashes:
            raise ValueError(f"Repeated raw image bytes: {row['sample_id']}")
        raw_hashes.add(row["raw_sha256"])
        path = data / "wheatseedbelt" / row["image"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["png_sha256"]:
            raise ValueError(f"Stored image hash mismatch: {row['sample_id']}")
        try:
            with Image.open(path) as image:
                values = extract(image)
        except ValueError as error:
            invalid.append({"sample_id": row["sample_id"], "split": row["split"],
                            "label": row["label"], "reason": str(error)})
            continue
        rows.append({**row, **values})
    frame = pd.DataFrame(rows).sort_values("sample_id")
    groups = {split: set(df.group) for split, df in frame.groupby("split")}
    if any(a & b for a, b in combinations(groups.values(), 2)):
        raise ValueError("An accession prefix crosses partitions")
    counts = frame.groupby(["split", "label"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=["train", "validation", "test"], columns=CLASSES, fill_value=0)
    if (counts < 20).any().any() or min(map(len, groups.values())) < 4:
        raise ValueError(f"Insufficient support after image quality filtering:\n{counts}")
    candidates = candidate_pairs(frame)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "feature_manifest.csv", index=False)
    for split, subset in frame.groupby("split"):
        subset[["sample_id", "packet", "group", "label", "raw_sha256", "png_sha256"]].to_csv(
            output / f"{split}_split_manifest.csv", index=False
        )
    summary = {
        "planned": len(planned), "verified": len(records), "retained": len(frame),
        "excluded": invalid, "class_counts": counts.to_dict(orient="index"),
        "groups": {name: sorted(values) for name, values in groups.items()},
        "exact_duplicate_raw_images": 0, "cross_split_near_duplicate_candidates": candidates,
        "features": FEATURES, "background_diagnostics": BACKGROUND,
        "acquisition_plan_sha256": hashlib.sha256((data / "wheatseedbelt-selection.json").read_bytes()).hexdigest(),
    }
    (output / "data_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Retained {len(frame)}/{len(records)}. Cross-split near-duplicate candidates: {len(candidates)}.")
    return frame


if __name__ == "__main__":
    audit()
