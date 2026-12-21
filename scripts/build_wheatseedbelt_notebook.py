"""Execute a standalone study notebook from accepted, persisted evidence."""
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient

OUT = Path("notebooks/09_wheatseedbelt_appearance.ipynb")
blocks = [
    ("Grain Quality and Seed Grading Using Machine Learning",
     "This notebook documents expert-defined WheatSeedBelt appearance labels and group-aware evaluation. "
     "All publisher benchmark packets had earlier experimental exposure. The benchmark results are subsequent evaluation."),
    ("code", """import json
from pathlib import Path
from IPython.display import Image, display
import pandas as pd
artifact = Path("artifacts/expanded")
def saved(name):
    return json.loads((artifact / name).read_text())
pd.DataFrame([saved("development_audit.json"), saved("test_audit.json")],
             index=["Development", "Subsequent benchmark"])[["eligible","retained","excluded"]]"""),
    ("code", """acquisition = saved("acquisition_summary.json")
benchmark = pd.read_csv(artifact / "test_manifest.csv", dtype={"group": str})
development = pd.read_csv(artifact / "development_manifest.csv", dtype={"group": str})
assert set(benchmark.group).isdisjoint(development.group)
pd.crosstab([benchmark.label, benchmark.belt], benchmark.accepted)"""),
    ("code", """pd.DataFrame(saved("validation_comparison.json"))[
    ["family", "features", "macro_f1", "fit_mean", "outer_mean", "outer_sd"]
]
"""),
    ("code", """display(Image(filename=artifact/"learning_curves.png"))
pd.DataFrame(saved("ablations.json"))[["features","macro_f1","outer_sd"]]"""),
    ("code", """f = saved("final_results.json")
pd.DataFrame([
    {"role":role,"family":f[role]["family"],"macro_F1":f[role]["macro_f1"],
     "accuracy":f[role]["accuracy"],"cluster_interval":f[role]["bootstrap_95"]["macro_f1"]}
    for role in ("champion","challenger")
])"""),
    ("code", """display(Image(filename=artifact/"shap_global.png"))
saved("shap_checks.json")"""),
    ("code", """from src.v2.expanded_explain import infer
from src.v2.expanded_features import ROOT
row = development.loc[development.accepted].iloc[0]
infer(ROOT / "images" / row.image)"""),
]
cells = [nb.v4.new_markdown_cell("# " + blocks[0][0] + "\n\n" + blocks[0][1])]
cells.extend(nb.v4.new_code_cell(body) for _, body in blocks[1:])
book = nb.v4.new_notebook(cells=cells)
book.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
NotebookClient(book, timeout=240, resources={"metadata": {"path": "."}}, kernel_name="python3").execute()
nb.write(book, OUT)
print(OUT)
