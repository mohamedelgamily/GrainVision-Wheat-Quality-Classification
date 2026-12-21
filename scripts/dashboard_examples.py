"""Select examples by label and stable identifier, without reading predictions."""
from src.v2.dashboard_inference import (ART, NESTED, analyze, decode, explain_current, image_for_demo,
                                        load_model, model_path)
from src.v2.expanded_experiment import write_json
import pandas as pd

manifest = pd.read_csv(ART / "development_manifest.csv")
features = pd.read_csv(ART / "development_features.csv")
model, columns = load_model(model_path())
features.groupby("label")[columns].median().to_csv(NESTED / "deployment_reference.csv", index=False)
demos = manifest.loc[manifest.accepted].sort_values("sample_id").groupby("label").head(1)
examples = demos[["sample_id", "label", "group", "image", "png_sha256"]].to_dict("records")
write_json(NESTED / "demonstrations.json", examples)
results = []
for demo in examples:
    result = analyze(decode(image_for_demo(demo)), model, columns)
    base, shap = explain_current(model, result["values"], result["label"])
    error = abs(base + shap.sum() - result["scores"][result["label"]])
    results.append({"sample_id": demo["sample_id"], "reference": demo["label"], "prediction": result["label"],
                    "probabilities": result["scores"], "shap_additivity_error": error})
write_json(NESTED / "demonstration_results.json", results)
