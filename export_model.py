"""Copy the logged MLflow model and run table into deploy/, so the online app works without mlflow.db."""
import json, os, shutil
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
with open("outputs/summary.json") as f:
    summary = json.load(f)

shutil.rmtree("deploy", ignore_errors=True)
os.makedirs("deploy/model")
mlflow.artifacts.download_artifacts(artifact_uri=summary["model_uri"], dst_path="deploy/model")

runs = mlflow.search_runs(experiment_names=["solar_forecaster"])
keep = [c for c in runs.columns if c == "tags.mlflow.runName" or c.startswith(("params.", "metrics."))]
runs[keep].to_csv("deploy/runs.csv", index=False)

mlflow.pytorch.load_model("deploy/model")      # check that the copy loads
print("EXPORT OK:", len(runs), "runs, model", summary["model_uri"])