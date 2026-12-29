"""Measure resubstitution scores for the exact validation-selected checkpoints."""
import json
import joblib
import pandas as pd
import torch
from scripts.train_primary import ROOT,RUNS,network,images,tensor,targets,scores
torch.set_num_threads(2)
rows=pd.read_csv(ROOT/"cohort.csv").query("partition=='train'")
y=targets(rows)
records=[]
for name in json.loads((ROOT/"evaluation.json").read_text()):
    path=RUNS/name;meta=json.loads((path/"completed.json").read_text())
    if "architecture" in meta:
        net,_,_=network(meta["architecture"]);net.load_state_dict(torch.load(path/"model.pt",map_location="cpu"));net.eval()
        arr=images(rows,meta["view"])
        with torch.no_grad():pred=torch.cat([net(tensor(arr[i:i+32])) for i in range(0,len(arr),32)]).argmax(1).numpy()
    else:pred=joblib.load(path/"model.joblib").predict(rows[meta["features"]])
    tr=scores(y,pred)
    records.append(dict(model=name,training_macro_f1=tr["macro_f1"],validation_macro_f1=meta["macro_f1"],gap=tr["macro_f1"]-meta["macro_f1"]))
pd.DataFrame(records).to_csv(ROOT/"fit_gap.csv",index=False)
