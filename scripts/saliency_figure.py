from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
A=Path("artifacts/research")
roles=json.loads((A/"selection.json").read_text())
cnn=next(n for n in roles["order"] if "net" in n)
t=pd.read_csv(A/"runs"/cnn/"evaluation.csv").merge(pd.read_csv(A/"cohort.csv")[["sample_id","image"]],on="sample_id")
labels=["FDK","Healthy","Unhealthy"]
t["pred"]=t[labels].idxmax(axis=1)
fig,axes=plt.subplots(1,4,figsize=(7.2,2))
for ax,rows in zip(axes,[*(t[(t.label==c)&(t.pred==c)] for c in labels),t[t.pred!=t.label]]):
    if rows.empty:ax.axis("off");continue
    r=rows.iloc[0];cam=np.load(Path("private/gradcam")/cnn/(r.image+".npy")).astype(float)
    ax.imshow(cam,cmap="inferno",vmin=0,vmax=1)
    ax.set_title(f"Ref. {r.label}\n{r.pred} {r[r.pred]:.0%}",fontsize=8)
    ax.axis("off")
fig.tight_layout();fig.savefig(A/"figures/saliency.png",dpi=160);plt.close(fig)
