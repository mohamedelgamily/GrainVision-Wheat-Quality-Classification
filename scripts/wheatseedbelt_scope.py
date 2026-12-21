"""Reconcile the publisher archive and saved manifests, then draw a utilization figure."""
from collections import Counter
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd

from scripts.acquire_wheatseedbelt import ArchiveTail, select_samples
from src.v2.expanded_experiment import CLASSES, digest, write_json

ART = Path("artifacts/expanded")
OUT = Path("artifacts/nested")
CACHE = Path(".v2/data")
PAPER = "https://doi.org/10.1109/ICCVW60793.2023.00073"
DATASET = "https://keyhannajafian.github.io/datasets/wheatseedbelt/"


def main():
    idx = CACHE / "wheatseedbelt-tail.bin"
    annotation = CACHE / "wheatseedbelt-csv-range.bin"
    previous = json.loads((ART / "acquisition_summary.json").read_text())
    assert digest(idx) == previous["index_sha256"] and digest(annotation) == previous["annotation_prefix_sha256"]
    with zipfile.ZipFile(ArchiveTail(idx.read_bytes())) as archive:
        files = {x.filename: x for x in archive.infolist() if not x.is_dir()}
    metadata, eligible, exclusions = select_samples(files, annotation.read_bytes(), cap=None)
    planned = json.loads((ART / "acquisition_plan.json").read_text())
    if planned != eligible:
        raise ValueError("Cached official archive and existing plan differ")
    sources = pd.DataFrame(metadata)
    ledger = pd.concat([pd.read_csv(ART / f"{name}_manifest.csv", dtype={"group": str})
                        for name in ("development", "test")], ignore_index=True)
    if len(ledger) != len(eligible) or set(ledger.sample_id) != {x["sample_id"] for x in eligible}:
        raise ValueError("Saved manifest identities do not cover the eligible population")
    accepted = ledger.loc[ledger.accepted]
    partitions = {split: {label: int(((sources.split == split) & (sources.label == label)).sum())
                          for label in CLASSES} for split in ("train", "validation", "test")}
    non_capture_members = sorted(x for x in files if not x.endswith(".npy"))
    result = {"published": 40420, "labeled": len(metadata), "unlabeled": 40420-len(metadata),
              "eligible": len(eligible), "retained": len(accepted), "exclusions": dict(exclusions),
              "preprocessing_rejected": int((~ledger.accepted).sum()),
              "labeled_percent": 100*len(metadata)/40420, "retained_labeled_percent": 100*len(accepted)/len(metadata),
              "retained_eligible_percent": 100*len(accepted)/len(ledger), "publisher_partitions": partitions,
              "archive_capture_members": len(files)-len(non_capture_members), "archive_other_members": non_capture_members,
              "archive_identity": {k: previous[k] for k in ("source","etag","archive_bytes","index_sha256","annotation_prefix_sha256","plan_sha256")},
              "publisher_paper_sha256": digest(".v2/nested-study/publisher.pdf"),
              "retained_classes": accepted.label.value_counts().to_dict(),
              "retained_by_group": accepted.groupby("group").label.value_counts().unstack(fill_value=0).to_dict("index"),
              "retained_by_original_split": accepted.groupby("split").label.value_counts().unstack(fill_value=0).to_dict("index"),
              "paper": PAPER, "dataset_page": DATASET,
              "paper_weighted_f1_percent": {"healthy_vs_unhealthy": 84.29, "fdk_vs_non_fdk": 56.35, "three_class": 68.30}}
    write_json(OUT / "dataset_scope.json", result)
    flow(result)


def flow(data):
    fig, ax = plt.subplots(figsize=(9.6,5.4), facecolor="#f8f4e9")
    ax.set(xlim=(0,12), ylim=(0,8))
    ax.axis("off")
    def box(x,y,w,text,primary=False):
        ax.add_patch(FancyBboxPatch((x,y),w,.82,boxstyle="round,pad=0.06,rounding_size=.12",
                                    facecolor="#183c2e" if primary else "#eee5cb", edgecolor="#b6aa89"))
        ax.text(x+w/2,y+.40,text,ha="center",va="center",fontsize=11,
                color="white" if primary else "#16342a", fontweight="bold")
    def link(x,y,xx,yy):
        ax.annotate("", (xx,yy), (x,y), arrowprops={"arrowstyle":"->", "color":"#7c704f", "lw":1.2})
    box(4,6.9,4,f"{data['published']:,} published images",True)
    box(.45,5.5,4,f"{data['unlabeled']:,} unlabeled")
    box(5.45,5.5,5.7,f"{data['labeled']:,} expert-labeled")
    link(5,6.9,2.45,6.34); link(7,6.9,8.3,6.34)
    box(.45,4.16,4,"352 accession overlap\n246 alternate belt")
    box(5.45,4.16,5.7,f"{data['eligible']:,} common-belt eligible")
    link(6.1,5.5,4.2,5.0); link(8.3,5.5,8.3,5.0)
    box(.45,2.82,4,f"{data['preprocessing_rejected']} boundary rejections")
    box(5.45,2.82,5.7,f"{data['retained']:,} retained observations",True)
    link(6.1,4.16,4.2,3.66); link(8.3,4.16,8.3,3.66)
    box(.7,.92,5.05,"A · Packet holdout\n1,207 fit · 2,104 benchmark")
    box(6.2,.92,5.05,"B · Five outer grouped folds\nEach retained image evaluated once")
    link(7.2,2.82,3.2,1.76); link(9.0,2.82,8.7,1.76)
    ax.text(6,.40,"Counts refer to images. Accession groups remain disjoint within each evaluated split.",
            ha="center", fontsize=9, color="#385047")
    fig.savefig(OUT / "dataset_utilization.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
