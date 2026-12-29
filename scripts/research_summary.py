"""Build concise human-readable findings from the frozen experiment records."""
import csv
import json
from pathlib import Path
import pandas as pd

R=Path("artifacts/research")
data=json.loads((R/"evaluation.json").read_text())
roles=json.loads((R/"selection.json").read_text())
champ=roles['champion']; best=data[champ];cl=data["logistic"]
paired=pd.read_csv(R/"paired_comparisons.csv")
def diff(a,b):
    p=paired[((paired.a==a)&(paired.b==b))|((paired.a==b)&(paired.b==a))].iloc[0]
    lo,hi=(p.lower,p.upper) if p.a==a else (-p.upper,-p.lower)
    return f"{data[a]['macro_f1']-data[b]['macro_f1']:+.3f} (95% packet interval {lo:+.3f} to {hi:+.3f})"
parts=[
("Matched comparison","Najafian et al. used the two CNNs on their original packet split.","Compare six families on the identical 632 IDs.",f"Selected CNN versus logistic macro F1 difference {diff(champ,'logistic')}.","paired_comparisons.csv","Six retrospective groups. Conditional interval.","Within-study comparison supported"),
("Background neutralization","The original paper segmented top views; SAMG-Net also investigates source effects.","Randomized initialization and data order matched for each standard/neutral pair.",f"Neutral minus standard macro F1: ResNet18 {diff('resnet18_neutral','resnet18_standard')}; EfficientNet-B0 {diff('efficientnet_b0_neutral','efficientnet_b0_standard')}.","evaluation.json","Removing background also changes edge contrast.","Direction depends on model and packet interval"),
("Explanation","Selvaraju et al. introduced Grad-CAM.","Quantify positive mass inside a fixed kernel mask and change only background pixels.",f"Champion mean mass {best['cam_inside_fraction']:.3f}; area {best['mask_area_fraction']:.3f}; mean prediction TV {best['background_swap_probability_tv']:.3f}.","runs/"+champ+"/evaluation.csv","Coarse spatial map, no lesion ground truth.","Spatial attribution only"),
("Efficiency","MobileNet-WDD reported 183 FPS under its hardware.","Measure model size and CPU inference on same project inputs.",f"Champion {best['model_bytes']/1e6:.2f} MB; logistic {cl['model_bytes']/1e6:.3f} MB.","evaluation.json","Hardware differs from published competitors.","Within-project size comparison"),
("Uncertainty-aware interface","SAMG-Net studied calibration and paired views.","Use validation to choose a selective operating point for a single-view live workflow.",f"Champion coverage {best['coverage']:.3f} with accepted accuracy {best['accepted_accuracy']}.","evaluation.json","No assessment of user outcomes, calibration or prospective safety.","Engineering demonstration"),
("External superiority","Original supervised EfficientNet-B0 accuracy 67.11%, weighted F1 68.30%.","Different population and input preparation.",f"GrainVision accuracy {best['accuracy']:.3f}; weighted F1 {best['weighted_f1']:.3f}.","competitor_comparison.csv","Cross-paper advantage unidentifiable.","Unsupported")]
cols=["Contribution","Competing work","Controlled difference or design","Measured result","Evidence under artifacts/research","Limitation","Conclusion"]
with (R/"contributions.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(cols);w.writerows(parts)
Path("docs/research_contributions.md").write_text("# Research contributions\n\n|"+"|".join(cols)+"|\n|"+"|".join(["---"]*len(cols))+"|\n"+"\n".join("|"+"|".join(row)+"|" for row in parts)+"\n")
lines=["# GrainVision wheat kernel appearance classification","",f"GrainVision compares four classical model families with ResNet18 and EfficientNet-B0 on 3,311 retained WheatSeedBelt captures. The app uses the validation-selected {champ} and generates Grad-CAM from its predicted class. On 632 kernels from six previously studied accession groups it achieved {best['accuracy']:.1%} accuracy, {best['macro_f1']:.3f} macro F1 and {best['fdk_recall']:.1%} FDK recall.","",
"## Run the inspection app","","Use Python 3.11 from the project root.","","\x60\x60\x60sh","python3.11 -m venv .venv","source .venv/bin/activate","python -m pip install -r requirements-research.txt","./scripts/launch_grainvision.sh","\x60\x60\x60","","Open http://127.0.0.1:8503. The production React build is included. Upload a compatible single-kernel conveyor capture, inspect the three probabilities and review indication, then expand the processing and explanation views. The local gallery needs verified source images. Obtain the images from the [official dataset site](https://keyhannajafian.github.io/datasets/wheatseedbelt/). The publication excludes private captures and overlays.","","## Study and verification","",
"- [Reproduction, data acquisition, MLflow and publication instructions](docs/reproduction.md)","- [Frozen experiment design](docs/experiment_plan.md)","- [Published research comparison](docs/literature_comparison.md)","- [Measured research contributions](docs/research_contributions.md)","- [Independent results notebook](notebooks/grainvision_primary.ipynb)","- [Frozen scores and class confusion matrices](artifacts/research/evaluation.json)","- [Final scientific review](docs/final_review.md)","","The earlier approximate 69% holdout accuracy and the publisher’s 67.11% supervised transfer result used different samples. This retrospective experiment does not establish external superiority. The outputs describe appearance and do not certify grade, food safety or toxin concentration.","","New Giza University · Selected Topics · Mohamed Elgamily (202300465) and Ibrahim Shalaby (202301022). Wheat photograph by [Cynthla, CC0](https://commons.wikimedia.org/wiki/File:Wheat_on_filed.jpeg)."]
Path("README.md").write_text("\n".join(lines)+"\n")
