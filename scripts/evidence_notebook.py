"""Execute the independent analysis notebook against frozen model outputs."""
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient

cells=[
("markdown","# GrainVision standalone classification study\nThe unit of evaluation is one retained capture. The resampling unit is the accession group. This notebook reads frozen predictions and does not fit a model."),
("code","import json\nfrom pathlib import Path\nimport pandas as pd\nfrom sklearn.metrics import f1_score, accuracy_score, recall_score\nroot=Path('artifacts/research')\ncohort=pd.read_csv(root/'cohort.csv')\nprint(cohort.groupby('partition').group.nunique())\npd.crosstab(cohort.partition,cohort.label)"),
("markdown","## Validation selection\n\nThe validation-selected champion is ResNet18 neutral at **61.39% (388/632)**. The challenger is ResNet18 standard at **62.97% (398/632)**. EfficientNet-B0 standard achieved the highest observed standalone accuracy at **66.93% (423/632)**. All three scores are retrospective, from the same six previously examined accessions. Independent prospective validation on new accessions and capture conditions remains pending."),
("code","roles=json.loads((root/'selection.json').read_text())\nprint(roles)\nlabels=['FDK','Healthy','Unhealthy']\nsummary=json.loads((root/'evaluation.json').read_text())\nout=[]\nfor arm,result in summary.items():\n    t=pd.read_csv(root/'runs'/arm/'evaluation.csv')\n    pred=t[labels].idxmax(axis=1)\n    score=f1_score(t.label,pred,average='macro')\n    assert abs(score-result['macro_f1'])<1e-9\n    weighted=f1_score(t.label,pred,average='weighted')\n    fdk=recall_score(t.label,pred,labels=['FDK'],average=None)[0]\n    assert abs(weighted-result['weighted_f1'])<1e-9 and abs(fdk-result['fdk_recall'])<1e-9\n    out.append([arm,len(t),score,weighted,accuracy_score(t.label,pred),fdk])\npd.DataFrame(out,columns=['model','kernels','macro F1','weighted F1','accuracy','FDK recall'])"),
("markdown","## Paired background experiment\nComparisons resample the same six evaluation groups for both models. The intervals condition on the trained checkpoints."),
("code","paired=pd.read_csv(root/'paired_comparisons.csv')\npaired[paired.apply(lambda x: {x.a,x.b} in [{'resnet18_standard','resnet18_neutral'},{'efficientnet_b0_standard','efficientnet_b0_neutral'}],axis=1)]"),
("markdown","## Grad-CAM and review thresholds\nActivation inside the mask is interpreted relative to foreground area. A large fraction alone does not establish disease localization."),
("code","pd.DataFrame(summary).T.reindex(columns=['cam_inside_fraction','mask_area_fraction','background_swap_probability_tv','coverage','accepted_accuracy'])"),
("markdown","## Comparison literature\nDifferences in task labels, devices, exclusions and packet composition constrain cross-paper comparisons."),
("code","pd.read_csv(root/'competitor_comparison.csv')[['title','dataset','accuracy','macro_f1','weighted_f1','comparability']]")]
n=nb.v4.new_notebook(cells=[(nb.v4.new_code_cell if k=='code' else nb.v4.new_markdown_cell)(s) for k,s in cells])
from jupyter_client import KernelManager
import sys
kernel = KernelManager(kernel_name="python3")
kernel.kernel_spec.argv[0] = sys.executable
NotebookClient(n, km=kernel, timeout=180, resources={"metadata":{"path":str(Path.cwd())}}).execute()
nb.write(n,"notebooks/grainvision_primary.ipynb")
