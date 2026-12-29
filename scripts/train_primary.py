"""Train only on the frozen development partitions. Checkpoints contain full CNN weights."""
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torchvision import models

from src.v2.expanded_features import SETS

ROOT = Path("artifacts/research")
RUNS = ROOT / "runs"
LABELS = ["FDK", "Healthy", "Unhealthy"]
SEED = 42


def network(arch, pretrained=False):
    if arch == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, 3)
        return net, net.layer4[-1], net.fc
    net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
    net.classifier = nn.Linear(net.classifier[1].in_features, 3)
    return net, net.features[-1], net.classifier


def tensor(rgb):
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(0, 3, 1, 2).float() / 255
    return (x - torch.tensor([.485,.456,.406])[None,:,None,None]) / torch.tensor([.229,.224,.225])[None,:,None,None]


def images(rows, mode):
    result = []
    for row in rows.itertuples():
        with np.load(Path("private/crops") / (row.image + ".npz")) as z:
            x = z["rgb"]
            if mode == "neutral":
                x[~z["mask"]] = 128
            result.append(x)
    return np.stack(result)


def scores(y, pred):
    return dict(macro_f1=f1_score(y,pred,average="macro"), accuracy=accuracy_score(y,pred),
                fdk_recall=recall_score(y,pred,labels=[0],average=None)[0])


def targets(rows):
    return np.array([LABELS.index(x) for x in rows.label])


def record(path, val, prob, start, extra):
    y = targets(val)
    output = val[["sample_id","group","label"]].copy()
    output[LABELS] = prob
    output.to_csv(path/"validation.csv",index=False)
    conf = prob.max(1)
    good = [float(t) for t in sorted(set(conf)) if (conf>=t).mean()>=.30 and
            (y[conf>=t]==prob.argmax(1)[conf>=t]).mean()>=.8]
    details = {**scores(y,prob.argmax(1)), "manual_review_below": min(good,default=1.01),
               "training_validation_seconds":time.monotonic()-start, **extra}
    (path/"completed.json").write_text(json.dumps(details,indent=2))
    print(path.name, details, flush=True)


def classical(train,val):
    lr = lambda: make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight="balanced",max_iter=1000))
    for name,model,features in [
        ("majority",DummyClassifier(strategy="most_frequent"),"normalized"),
        ("logistic",lr(),"normalized"), ("background_control",lr(),"background"),
        ("forest",RandomForestClassifier(n_estimators=200,min_samples_leaf=4,class_weight="balanced",random_state=42,n_jobs=2),"normalized"),
        ("boosting",HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,early_stopping=False,random_state=42),"normalized")]:
        path=RUNS/name
        path.mkdir(parents=True,exist_ok=True)
        if (path/"completed.json").exists(): continue
        start=time.monotonic()
        cols=SETS[features]
        model.fit(train[cols],targets(train))
        joblib.dump(model,path/"model.joblib",compress=3)
        record(path,val,model.predict_proba(val[cols]),start,{"features":cols})


def cnn(arch,mode,train,val):
    path=RUNS/(arch+"_"+mode)
    path.mkdir(parents=True,exist_ok=True)
    if (path/"completed.json").exists(): return
    start=time.monotonic()
    torch.manual_seed(SEED)
    net,_,head=network(arch,True)
    net.eval()
    x=images(train,mode)
    v=images(val,mode)
    y=torch.tensor(targets(train))
    vy=torch.tensor(targets(val))
    weights=torch.bincount(y).float().rsqrt()
    loss_fn=nn.CrossEntropyLoss(weight=weights)
    history=[]
    best=-1
    handle=head.register_forward_pre_hook(lambda _,args: captured.append(args[0].detach()))
    def embed(arr,flip):
        result=[]
        for i in range(0,len(arr),32):
            batch=tensor(arr[i:i+32])
            if flip: batch=batch.flip([-1])
            captured.clear()
            with torch.no_grad(): net(batch)
            result.append(captured[0])
        return torch.cat(result)
    captured=[]
    embeds=[embed(x,False),embed(x,True)]
    ve=embed(v,False)
    handle.remove()
    optimizer=torch.optim.AdamW(head.parameters(),lr=.003)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,15)
    def measure(epoch,stage,train_loss,logits):
        nonlocal best, best_epoch
        proba=logits.detach().softmax(1).numpy()
        row={"epoch":epoch,"stage":stage,"train_loss":train_loss,
             "validation_loss":loss_fn(logits,vy).item(),**scores(vy.numpy(),proba.argmax(1))}
        history.append(row)
        pd.DataFrame(history).to_csv(path/"curves.csv",index=False)
        if row["macro_f1"]>best:
            best=row["macro_f1"]
            best_epoch=epoch
            torch.save(net.state_dict(),path/"model.pt.tmp")
            os.replace(path/"model.pt.tmp",path/"model.pt")
            np.save(path/"validation_prob.npy",proba)
    best_epoch=0
    for epoch in range(1,16):
        losses=[]
        for ids in torch.randperm(len(y)).split(64):
            logits=head(embeds[epoch%2][ids])
            loss=loss_fn(logits,y[ids])
            optimizer.zero_grad();loss.backward();optimizer.step()
            losses.append(loss.item())
        sched.step()
        with torch.no_grad(): measure(epoch,"head",float(np.mean(losses)),head(ve))
        if epoch-best_epoch>=4: break
    net.load_state_dict(torch.load(path/"model.pt",map_location="cpu"))
    net.requires_grad_(False)
    block=net.layer4[-1] if arch=="resnet18" else net.features[-1]
    block.requires_grad_(True)
    head.requires_grad_(True)
    opt=torch.optim.AdamW(filter(lambda p:p.requires_grad,net.parameters()),lr=.0001)
    losses=[]
    for ids in torch.randperm(len(y)).split(32):
        batch=tensor(x[ids.numpy()])
        batch[::2]=batch[::2].flip([-1])
        loss=loss_fn(net(batch),y[ids])
        opt.zero_grad();loss.backward();opt.step()
        losses.append(loss.item())
    with torch.no_grad():
        logits=torch.cat([net(tensor(v[i:i+32])) for i in range(0,len(v),32)])
        measure(epoch+1,"final_block",float(np.mean(losses)),logits)
    record(path,val,np.load(path/"validation_prob.npy"),start,{"architecture":arch,"view":mode,"best_epoch":best_epoch})


def main():
    os.environ["TORCH_HOME"]=str(Path("private/torch").resolve())
    torch.set_num_threads(2)
    df=pd.read_csv(ROOT/"cohort.csv")
    train=df[df.partition=="train"]
    val=df[df.partition=="validation"]
    classical(train,val)
    for arch in ("resnet18","efficientnet_b0"):
        for mode in ("standard","neutral"):
            cnn(arch,mode,train,val)
    candidates=[p for p in RUNS.iterdir() if p.name!="background_control"]
    def rank(path):
        d=json.loads((path/"completed.json").read_text())
        model=next(path.glob("model.*"))
        return (-d["macro_f1"],-d["fdk_recall"],-d["accuracy"],model.stat().st_size)
    order=[p.name for p in sorted(candidates,key=rank)]
    (ROOT/"selection.json").write_text(json.dumps({"champion":order[0],"challenger":order[1],"order":order},indent=2))


if __name__=="__main__":
    main()
