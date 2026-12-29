"""Render local Grad-CAM review panels from frozen maps and verified captures."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

root=Path("artifacts/research")
cohort=pd.read_csv(root/"cohort.csv").set_index("sample_id")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("capture_cache", nargs="+", type=Path)
sources = parser.parse_args().capture_cache
available={}
for row in cohort[cohort.partition=="evaluation"].itertuples():
    paths=[folder/row.image for folder in sources]
    candidate=next((p for p in paths if p.is_file() and not p.stat().st_flags & 0x40000000
                    and hashlib.sha256(p.read_bytes()).hexdigest()==row.png_sha256),None)
    if candidate and not (Path("private/crops")/(row.image+".npz")).stat().st_flags & 0x40000000:
        available[row.Index]=candidate
labels=["FDK","Healthy","Unhealthy"]
output=Path("private/visuals")
index={}
for arch in ["resnet18_neutral","efficientnet_b0_standard"]:
    table=pd.read_csv(root/"runs"/arch/"evaluation.csv").set_index("sample_id")
    table=table[table.index.isin(available)].copy()
    table["predicted"]=table[labels].idxmax(axis=1)
    table["confidence"]=table[labels].max(axis=1)
    cols=["Original capture","CNN input","Grad-CAM","Input overlay"]
    fig,axes=plt.subplots(6,4,figsize=(9.5,12))
    index[arch]=[]
    used=set()
    categories=[("Correct FDK",lambda d: (d.label=="FDK") & (d.predicted==d.label),"confidence",False),
                ("Correct Healthy",lambda d: (d.label=="Healthy") & (d.predicted==d.label),"confidence",False),
                ("Correct Unhealthy",lambda d: (d.label=="Unhealthy") & (d.predicted==d.label),"confidence",False),
                ("Incorrect",lambda d: d.predicted!=d.label,"confidence",False),
                ("Ambiguous",lambda d: d.confidence<.45,"confidence",True),
                ("Background sensitive",lambda d: d.background_swap_probability_tv>=.25,"background_swap_probability_tv",False)]
    for i,(name,filter_by,key,ascending) in enumerate(categories):
        candidates=table[filter_by(table) & ~table.index.isin(used)].sort_values(key,ascending=ascending)
        for sid,row in candidates.iterrows():
            image=cohort.loc[sid,"image"]
            cam_path=Path("private/gradcam")/arch/(image+".npy")
            if cam_path.is_file() and not cam_path.stat().st_flags & 0x40000000:
                break
        else:
            raise ValueError(f"No available example for {arch} {name}")
        used.add(sid)
        with np.load(Path("private/crops")/(image+".npz")) as pixels:
            rgb,mask=pixels["rgb"],pixels["mask"]
        if arch.endswith("neutral"):
            rgb[~mask]=128
        cam=np.load(cam_path).astype(float)
        with Image.open(available[sid]) as original:
            axes[i,0].imshow(original)
        axes[i,1].imshow(rgb)
        axes[i,2].imshow(cam,cmap="inferno",vmin=0,vmax=1)
        axes[i,3].imshow(rgb)
        axes[i,3].imshow(cam,cmap="inferno",vmin=0,vmax=1,alpha=.45)
        axes[i,0].set_ylabel(name,fontsize=8)
        axes[i,0].set_xlabel(f"Reference {row.label}",fontsize=8)
        axes[i,3].set_xlabel(f"Predicted {row.predicted} {row.confidence:.1%}",fontsize=8)
        for ax in axes[i]:
            ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():spine.set_visible(False)
        index[arch].append(dict(category=name,sample_id=sid,reference=row.label,prediction=row.predicted,
                                score=row.confidence,background_swap_tv=row.background_swap_probability_tv))
    for ax,title in zip(axes[0],cols):ax.set_title(title)
    fig.suptitle(arch.replace("_"," "),fontsize=17)
    fig.tight_layout(rect=(0,0,1,.97))
    fig.savefig(output/(arch+"_full_capture.png"),dpi=145)
    plt.close(fig)
(output/"full_capture_index.json").write_text(json.dumps(index,indent=2)+"\n")
