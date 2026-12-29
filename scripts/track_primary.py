"""Import immutable completed runs into a local MLflow store and verify registry loads."""
import hashlib
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.pytorch
import mlflow.sklearn
import pandas as pd
import torch
from mlflow import MlflowClient

from scripts.train_primary import ROOT,RUNS,network,images,tensor

STORE=Path("tracking")
REGISTERED="GrainVisionAppearance"


def main():
    STORE.mkdir(exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///"+str((STORE/"tracking.sqlite").resolve()))
    client=MlflowClient()
    name="GrainVision packet-held comparison"
    exp=client.get_experiment_by_name(name)
    ident=exp.experiment_id if exp else client.create_experiment(name,(STORE/"artifacts").resolve().as_uri())
    data=json.loads((ROOT/"evaluation.json").read_text())
    roles=json.loads((ROOT/"selection.json").read_text())
    entries=[]
    for arm,metrics in data.items():
        path=RUNS/arm
        meta=json.loads((path/"completed.json").read_text())
        existing=client.search_runs([ident],filter_string=f"tags.arm = '{arm}' and attributes.status = 'FINISHED'")
        if existing:
            rid=existing[0].info.run_id
        else:
            with mlflow.start_run(experiment_id=ident,run_name=arm,tags={"arm":arm}) as run:
                rid=run.info.run_id
                args={"seed":42,"model":arm,"split":"historical outer 1 / inner 1","dataset":"WheatSeedBelt",
                      "cohort_sha256":hashlib.sha256((ROOT/"cohort.csv").read_bytes()).hexdigest()}
                if "architecture" in meta:
                    args.update(architecture=meta["architecture"],view=meta["view"],weights="ImageNet1K_V1",
                                resolution=96,optimizer="AdamW",head_lr=.003,block_lr=.0001,head_batch=64,
                                block_batch=32,augmentation="horizontal flip train only",weighting="inverse square root",
                                selected_epoch=meta["best_epoch"],early_stop_patience=4,scheduler="head cosine; one final block epoch")
                    curves=pd.read_csv(path/"curves.csv")
                    for r in curves.to_dict("records"):
                        mlflow.log_metrics({f"epoch_{k}":v for k,v in r.items() if k not in ("stage","epoch")},step=r["epoch"])
                mlflow.log_params(args)
                mlflow.log_metrics({f"evaluation_{k}":v for k,v in metrics.items() if isinstance(v,(float,int))})
                mlflow.log_metrics({f"development_{k}":v for k,v in meta.items() if isinstance(v,(float,int))})
                for artifact in [*path.glob("*.csv"),path/"completed.json",ROOT/"selection.json",ROOT/"paired_comparisons.csv"]:
                    mlflow.log_artifact(str(artifact))
                mlflow.log_dict(metrics,"evaluation_summary.json")
                mlflow.log_artifact("docs/experiment_plan.md")
                for figure in (ROOT/"figures").glob("*.png"):
                    mlflow.log_artifact(str(figure),"figures")
                if (ROOT/"gradcam_sanity.csv").exists():
                    mlflow.log_artifact(str(ROOT/"gradcam_sanity.csv"))
                if "architecture" in meta:
                    net,_,_=network(meta["architecture"])
                    net.load_state_dict(torch.load(path/"model.pt",map_location="cpu"))
                    mlflow.pytorch.log_model(net.eval(),"model",pip_requirements=["torch==2.2.2","torchvision==0.17.2"])
                else:
                    mlflow.sklearn.log_model(joblib.load(path/"model.joblib"),"model",pip_requirements=["scikit-learn==1.6.1"])
        entries.append({"arm":arm,"run_id":rid})
        for alias in ("champion","challenger"):
            if roles[alias]==arm:
                versions=client.search_model_versions(f"name='{REGISTERED}'")
                found=[v for v in versions if v.run_id==rid]
                version=found[0] if found else mlflow.register_model(f"runs:/{rid}/model",REGISTERED)
                client.set_registered_model_alias(REGISTERED,alias,version.version)
                uri=f"models:/{REGISTERED}@{alias}"
                if "architecture" in meta:
                    restored=mlflow.pytorch.load_model(uri)
                    assert restored is not None
                else:
                    assert mlflow.sklearn.load_model(uri) is not None
                entries[-1].update(alias=alias,version=version.version)
        row=client.get_run(rid)
        assert abs(row.data.metrics["evaluation_macro_f1"]-metrics["macro_f1"])<1e-10
    pd.DataFrame(entries).to_csv(ROOT/"mlflow_runs.csv",index=False)

if __name__=="__main__":main()
