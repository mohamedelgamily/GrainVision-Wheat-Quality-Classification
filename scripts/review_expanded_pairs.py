"""Create local side-by-side views for flagged WheatSeedBelt pairs."""
import argparse
from hashlib import sha256
import json

from PIL import Image, ImageDraw, ImageOps
import numpy as np

from src.v2.expanded_features import ART, ROOT, direct_view


def read(sample, method):
    filename = sha256(sample.encode()).hexdigest()[:24] + ".png"
    with Image.open(ROOT / "images" / filename) as source:
        frame = source.copy()
        roi, mask, _, _ = direct_view(source, method)
    y, x = np.where(mask)
    fg = Image.fromarray(np.where(mask[:, :, None], roi, 246).astype("uint8"))
    fg = fg.crop((x.min(), y.min(), x.max() + 1, y.max() + 1))
    return ImageOps.contain(frame, (220, 151)), ImageOps.contain(fg, (155, 150))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=["development", "benchmark", "benchmark_internal"])
    scope = parser.parse_args().scope
    candidates = ART / f"{scope}_duplicates.json"
    rows = json.loads(candidates.read_text())
    method = json.loads((ART / "preprocessing_freeze.json").read_text())["method"]
    folder = ROOT / f"{scope}-pair-review"
    folder.mkdir(exist_ok=True)
    for offset in range(0, len(rows), 6):
        sheet = Image.new("RGB", (1160, 1310), "white")
        labels = ImageDraw.Draw(sheet)
        for index, row in enumerate(rows[offset:offset + 6]):
            x = index % 2 * 580 + 12
            y = index // 2 * 430 + 16
            labels.text((x, y), f"{index+offset+1}: Crop {row['crop_distance']} / full {row['frame_distance']}",
                        fill="black")
            for side, key in enumerate(("left", "right")):
                original, crop = read(row[key], method)
                left_x = x + side * 268
                labels.text((left_x, y + 22), row[key], fill="black")
                sheet.paste(original, (left_x, y + 45))
                sheet.paste(crop, (left_x, y + 215))
        sheet.save(folder / f"pairs-{offset // 6 + 1:02d}.png")
    print(f"{len(rows)} candidate pairs in {folder}")


if __name__ == "__main__":
    main()
