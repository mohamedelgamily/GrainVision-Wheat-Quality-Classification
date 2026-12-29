"""Evaluate frozen models once and derive paired statistics from saved predictions."""
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, balanced_accuracy_score
from torch.nn import functional as F

from scripts.train_primary import LABELS, ROOT, RUNS, images, network, scores, targets, tensor


def gradcam(net, layer, batch):
    activations=[]
    handle=layer.register_forward_hook(lambda _,args,out: activations.append(out))
    try:
        with torch.enable_grad():
            logits=net(batch.requires_grad_(True))
            cls=logits.argmax(1)
            gradient=torch.autograd.grad(logits.gather(1,cls[:,None]).sum(),activations[0])[0]
            raw=(activations[0]*gradient.mean((2,3),keepdim=True)).sum(1,keepdim=True).relu()
            maps=F.interpolate(raw,size=batch.shape[2:],mode="bilinear",align_corners=False)[:,0]
            maps=maps/maps.amax((1,2),keepdim=True).clamp_min(1e-9)
        return logits.detach().softmax(1).numpy(),maps.detach().numpy()
    finally:
        handle.remove()


def macro(matrix):
    diag=np.diagonal(matrix,axis1=-2,axis2=-1)
    denom=matrix.sum(-1)+matrix.sum(-2)
    return np.mean(np.divide(2*diag,denom,out=np.zeros_like(diag,dtype=float),where=denom>0),axis=-1)


def main():
    torch.set_num_threads(2)
    roles=json.loads((ROOT/"selection.json").read_text())
    df=pd.read_csv(ROOT/"cohort.csv")
    test=df[df.partition=="evaluation"].copy()
    y=targets(test)
    groups=np.unique(test.group)
    draw=np.random.default_rng(42).integers(len(groups),size=(2000,len(groups)))
    estimates={}
    summary={}
    for name in roles["order"]+["background_control"]:
        path=RUNS/name
        meta=json.loads((path/"completed.json").read_text())
        output=path/"evaluation.csv"
        binary=path/("model.pt" if "architecture" in meta else "model.joblib")
        digest=hashlib.sha256(binary.read_bytes()).hexdigest()
        if not output.exists():
            table=test[["sample_id","group","label"]].copy()
            if "architecture" in meta:
                net,layer,_=network(meta["architecture"])
                net.load_state_dict(torch.load(binary,map_location="cpu"));net.eval()
                imgs=images(test,meta["view"])
                alt=images(test,"neutral" if meta["view"]=="standard" else "standard")
                probs=[];changes=[];inside=[];fractions=[];times=[]
                for i in range(0,len(test),16):
                    b=tensor(imgs[i:i+16])
                    start=time.perf_counter()
                    with torch.no_grad(): pred=net(b).softmax(1).numpy()
                    times.extend([(time.perf_counter()-start)*1000/len(b)]*len(b))
                    cam_probs,cams=gradcam(net,layer,b)
                    np.testing.assert_allclose(cam_probs,pred,atol=2e-6)
                    with torch.no_grad(): changed=net(tensor(alt[i:i+16])).softmax(1).numpy()
                    changes.extend(abs(changed-pred).sum(1)/2)
                    probs.extend(pred)
                    for j,cam in enumerate(cams):
                        row=test.iloc[i+j]
                        with np.load(Path("private/crops")/(row.image+".npz")) as crop: mask=crop["mask"]
                        inside.append(float(cam[mask].sum()/cam.sum()) if cam.sum()>0 else np.nan)
                        fractions.append(mask.mean())
                        dest=Path("private/gradcam")/name
                        dest.mkdir(parents=True,exist_ok=True)
                        np.save(dest/(row.image+".npy"),cam.astype("float16"))
                table["cam_inside_fraction"]=inside
                table["mask_area_fraction"]=fractions
                table["background_swap_probability_tv"]=changes
                table["inference_ms_per_item"]=times
            else:
                model=joblib.load(binary)
                start=time.perf_counter()
                probs=model.predict_proba(test[meta["features"]])
                table["inference_ms_per_item"]=(time.perf_counter()-start)*1000/len(test)
            table[LABELS]=np.asarray(probs)
            table["model_sha256"]=digest
            table.to_csv(output.with_suffix(".tmp"),index=False)
            output.with_suffix(".tmp").replace(output)
        table=pd.read_csv(output)
        assert table.sample_id.tolist()==test.sample_id.tolist() and set(table.model_sha256)=={digest}
        p=table[LABELS].to_numpy()
        np.testing.assert_allclose(p.sum(1),1,atol=1e-5)
        labels=p.argmax(1)
        mats=np.stack([confusion_matrix(y[test.group==g],labels[test.group==g],labels=range(3)) for g in groups])
        boot=macro(mats[draw].sum(1))
        estimates[name]=boot
        report=classification_report(y,labels,target_names=LABELS,output_dict=True,zero_division=0)
        accept=p.max(1)>=meta["manual_review_below"]
        summary[name]={**scores(y,labels),"weighted_f1":report["weighted avg"]["f1-score"],
            "balanced_accuracy":balanced_accuracy_score(y,labels),"roc_auc_macro_ovr":roc_auc_score(y,p,multi_class="ovr"),
            "class_report":report,"n":len(y),"groups":len(groups),"macro_f1_ci":np.quantile(boot,[.025,.975]).tolist(),
            "group_confusion":dict(zip(map(str,groups),mats.tolist())),"confusion":mats.sum(0).tolist(),
            "normalized_confusion":(mats.sum(0)/mats.sum(0).sum(1)[:,None]).tolist(),
            "coverage":float(accept.mean()),"accepted_accuracy":float((labels[accept]==y[accept]).mean()) if accept.any() else None,
            "inference_ms_per_item":table.inference_ms_per_item.mean(),"model_bytes":binary.stat().st_size}
        for col in ("cam_inside_fraction","background_swap_probability_tv","mask_area_fraction"):
            if col in table: summary[name][col]=table[col].mean()
    (ROOT/"evaluation.json").write_text(json.dumps(summary,indent=2))
    paired=[{"a":a,"b":b,"delta_macro_f1":summary[a]["macro_f1"]-summary[b]["macro_f1"],
             "lower":np.quantile(estimates[a]-estimates[b],.025),"upper":np.quantile(estimates[a]-estimates[b],.975)}
            for i,a in enumerate(summary) for b in list(summary)[i+1:]]
    pd.DataFrame(paired).to_csv(ROOT/"paired_comparisons.csv",index=False)


if __name__=="__main__":
    main()
