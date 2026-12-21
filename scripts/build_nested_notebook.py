"""Execute the complementary-study notebook entirely from verified saved evidence."""
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient

notebook = nb.v4.new_notebook(cells=[
    nb.v4.new_markdown_cell("# Grain Quality and Seed Grading\n\nExperiment B is exploratory nested grouped "
                            "cross-validation. The deployed model comes from the preserved packet holdout."),
    nb.v4.new_code_cell("""import json
from pathlib import Path
import pandas as pd
from IPython.display import Image, display
p = Path('artifacts/nested')
def load(name):
    return json.loads((p/name).read_text())
d = load('dataset_scope.json')
pd.Series({key:d[key] for key in ('published','labeled','unlabeled','eligible','retained')})"""),
    nb.v4.new_code_cell("""plan = load('split_manifest.json')
pd.DataFrame([{'fold':f['fold'],'fit':f['development']['records'],'fit groups':len(f['development']['groups']),
               'evaluation':f['evaluation']['records'],'evaluation groups':len(f['evaluation']['groups'])}
              for f in plan['folds']])"""),
    nb.v4.new_code_cell("""summary = pd.DataFrame(load('comparison.json')['models'])
summary.loc[summary.representation=='normalized',
 ['family','macro_f1','outer_mean_macro_f1','outer_sd_macro_f1','weighted_f1','accuracy']]"""),
    nb.v4.new_code_cell("""display(Image(filename=p/'learning_curve.png'))
pd.DataFrame(load('demonstration_results.json'))[['reference','prediction','shap_additivity_error']]"""),
    nb.v4.new_code_cell("""from scripts.verify_nested_study import check
check()"""),
])
notebook.metadata.kernelspec = {"display_name":"Python 3","language":"python","name":"python3"}
NotebookClient(notebook,timeout=360,kernel_name="python3").execute()
nb.write(notebook, "notebooks/10_wheatseedbelt_grouped_evaluation.ipynb")
