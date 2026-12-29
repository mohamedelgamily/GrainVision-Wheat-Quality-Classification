"""Measure warm single-item model latency on the same development inputs."""
import json
import os
from pathlib import Path
import statistics
import sys
import time

import joblib
import numpy as np
import pandas as pd
import psutil
import torch
from scripts.train_primary import ROOT,RUNS,network,images,tensor

def profile(name):
    path=RUNS/name
    meta=json.loads((path/"completed.json").read_text())
    rows=pd.read_csv(ROOT/"cohort.csv").query("partition=='train'").head(24)
    process=psutil.Process()
    base=process.memory_info().rss
    if "architecture" in meta:
        net,_,_=network(meta["architecture"])
        net.load_state_dict(torch.load(path/"model.pt",map_location="cpu"));net.eval()
        batch=tensor(images(rows,meta["view"]))
        predict=lambda i: net(batch[i:i+1])
    else:
        model=joblib.load(path/"model.joblib")
        tab=rows[meta["features"]]
        predict=lambda i:model.predict_proba(tab.iloc[i:i+1])
    timings=[]
    with torch.no_grad():
        for i in range(3+len(rows)):
            start=time.perf_counter_ns();predict(i%len(rows));elapsed=(time.perf_counter_ns()-start)/1e6
            if i>=3:timings.append(elapsed)
    return {"model":name,"median_ms":statistics.median(timings),"p90_ms":float(np.quantile(timings,.9)),
            "measured_items":len(timings),"resident_after_bytes":process.memory_info().rss,
            "resident_before_load_bytes":base}
if __name__=="__main__":
    import subprocess
    torch.set_num_threads(2)
    if len(sys.argv)>1: print(json.dumps(profile(sys.argv[1])))
    else:
        from concurrent.futures import ThreadPoolExecutor
        names=list(json.loads((ROOT/"evaluation.json").read_text()))
        def run(n):
            return json.loads(subprocess.check_output([sys.executable,"-m","scripts.profile_primary",n],text=True))
        pd.DataFrame([run(n) for n in names]).to_csv(ROOT/"latency_memory.csv",index=False)
