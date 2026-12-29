"""Generate reporting charts and private pixel evidence from frozen evaluations."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.train_primary import ROOT,RUNS,LABELS

FIG=ROOT/"figures"


def finish(fig,name):
    fig.tight_layout()
    fig.savefig(FIG/(name+".png"),dpi=155,bbox_inches="tight")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    data=json.loads((ROOT/"evaluation.json").read_text())
    df=pd.read_csv(ROOT/"cohort.csv")
    roles=json.loads((ROOT/"selection.json").read_text())
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(figsize=(7,2.8))
    pd.crosstab(df.partition,df.label).loc[["train","validation","evaluation"]].plot.barh(ax=ax,color=["#a44932","#4c7851","#b78a45"])
    ax.set(xlabel="Number of retained kernels",ylabel="")
    finish(fig,"partitions")
    fig,ax=plt.subplots(figsize=(7,3.8))
    names=list(data)
    y=np.arange(len(names))
    for metric,offset in [("accuracy",-.18),("macro_f1",.18)]:
        ax.barh(y+offset,[data[n][metric] for n in names],.32,label=metric)
    ax.set(yticks=y,yticklabels=names,xlim=(0,1));ax.legend()
    finish(fig,"performance")
    fig,axes=plt.subplots(1,2,figsize=(8,3.3))
    for n in names:
        curve=RUNS/n/"curves.csv"
        if not curve.exists(): continue
        t=pd.read_csv(curve)
        axes[0].plot(t.epoch,t.train_loss,label=n)
        axes[0].plot(t.epoch,t.validation_loss,ls="--",color=axes[0].lines[-1].get_color())
        axes[1].plot(t.epoch,t.macro_f1,label=n)
    axes[0].set(title="Cross-entropy loss",xlabel="Epoch");axes[1].set(title="Validation macro F1",xlabel="Epoch")
    axes[1].legend(fontsize=6);finish(fig,"curves")
    champ=roles["champion"]
    fig,axs=plt.subplots(1,2,figsize=(7,3))
    for ax,m,title,fmt in zip(axs,(data[champ]["confusion"],data[champ]["normalized_confusion"]),("Count","Fraction of reference class"),("d",".2f")):
        ax.imshow(m,cmap="Blues")
        for i in range(3):
            for j in range(3):ax.text(j,i,format(m[i][j],fmt),ha="center",color="white" if m[i][j]>np.max(m)*.6 else "black")
        ax.set(title=title,xticks=range(3),yticks=range(3),xticklabels=LABELS,yticklabels=LABELS,xlabel="Predicted",ylabel="Reference")
    finish(fig,"champion_confusion")
    fig,axs=plt.subplots(1,2,figsize=(8,3.3))
    for n in names:
        d=data[n]
        axs[0].scatter(d["inference_ms_per_item"],d["accuracy"],label=n)
        axs[1].barh(n,d["model_bytes"]/1e6)
    axs[0].set(xscale="log",xlabel="Batched CPU ms per item",ylabel="Accuracy");axs[0].legend(fontsize=5)
    axs[1].set(xscale="log",xlabel="Serialized MB")
    finish(fig,"efficiency")
    private=Path("private/visuals");private.mkdir(exist_ok=True)
    for name in names:
        if "cam_inside_fraction" not in data[name]:continue
        table=pd.read_csv(RUNS/name/"evaluation.csv").merge(df[["sample_id","image"]],on="sample_id",validate="one_to_one")
        table["predicted"]=table[LABELS].idxmax(axis=1)
        candidates=[(lab,table[(table.label==lab)&(table.predicted==lab)]) for lab in LABELS]
        candidates.extend([("Error",table[table.label!=table.predicted]),("Ambiguous",table.iloc[np.argsort(table[LABELS].max(axis=1))]),
                           ("Background",table.sort_values("cam_inside_fraction"))])
        fig,axs=plt.subplots(len(candidates),4,figsize=(7,10))
        for i,(label,rows) in enumerate(candidates):
            if rows.empty:
                for ax in axs[i]:ax.axis("off")
                continue
            r=rows.iloc[0]
            with np.load(Path("private/crops")/(r.image+".npz")) as z: rgb=z["rgb"];mask=z["mask"]
            proc=rgb.copy()
            if name.endswith("neutral"):proc[~mask]=128
            cam=np.load(Path("private/gradcam")/name/(r.image+".npy")).astype(float)
            for ax,img in zip(axs[i],(rgb,proc,cam,proc)):ax.imshow(img,cmap="inferno",vmin=0,vmax=1);ax.set_xticks([]);ax.set_yticks([])
            axs[i,3].imshow(cam,cmap="inferno",vmin=0,vmax=1,alpha=.43)
            axs[i,0].set_ylabel(label+"\n"+r.label,fontsize=7)
            axs[i,3].set_xlabel(f"{r.predicted} · {r[r.predicted]:.1%}",fontsize=7)
        for ax,title in zip(axs[0],["Input crop","Model pixels","Grad-CAM","Overlay"]):ax.set_title(title)
        fig.suptitle(name);fig.tight_layout();fig.savefig(private/(name+".png"),dpi=120);plt.close(fig)


if __name__=="__main__":main()
