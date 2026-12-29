"""Audit saliency response to head randomization using fixed evaluation identities."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from scripts.train_primary import ROOT,RUNS,images,network,tensor
from scripts.evaluate_primary import gradcam

torch.set_num_threads(2)
df=pd.read_csv(ROOT/"cohort.csv")
rows=df[df.partition=="evaluation"].groupby(["group","label"],sort=True).head(1)
results=[]
for path in sorted(RUNS.glob("*")):
    meta=json.loads((path/"completed.json").read_text())
    if "architecture" not in meta:continue
    net,layer,head=network(meta["architecture"])
    net.load_state_dict(torch.load(path/"model.pt",map_location="cpu"));net.eval()
    x=tensor(images(rows,meta["view"]))
    orig,cam=gradcam(net,layer,x)
    torch.manual_seed(42);head.reset_parameters()
    # Keep the original decision class fixed after randomizing the final head.
    capture=[]
    handle=layer.register_forward_hook(lambda _,args,out:capture.append(out))
    logits=net(x)
    idx=torch.from_numpy(orig.argmax(1))
    grad=torch.autograd.grad(logits.gather(1,idx[:,None]).sum(),capture[0])[0]
    m=(capture[0]*grad.mean((2,3),keepdim=True)).sum(1,keepdim=True).relu()
    random_maps=torch.nn.functional.interpolate(m,size=x.shape[2:],mode="bilinear",align_corners=False).detach().numpy()[:,0]
    handle.remove()
    for row,a,b in zip(rows.itertuples(),cam,random_maps):
        score=spearmanr(a.ravel(),b.ravel()).statistic if a.max()>a.min() and b.max()>b.min() else None
        results.append(dict(model=path.name,sample_id=row.sample_id,group=row.group,reference=row.label,
                            rank_correlation=score,original_constant=bool(np.ptp(a)==0),randomized_constant=bool(np.ptp(b)==0)))
pd.DataFrame(results).to_csv(ROOT/"gradcam_sanity.csv",index=False)
