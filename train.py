import json, os, copy, random
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow, numpy as np, optuna, torch
from torch import nn
from torch.utils.data import DataLoader
from data import FEATURES, SolarDataset, load_frame, split
from model import SolarMLP

TRIALS, EPOCHS, PATIENCE = 15, 10, 3
random.seed(42); np.random.seed(42); torch.manual_seed(42)
os.makedirs("outputs", exist_ok=True)
loss_fn = nn.MSELoss()

train_df, val_df, test_df = split(load_frame())
train_ds, val_ds, test_ds = map(SolarDataset, (train_df, val_df, test_df))
mean, std = train_ds.X.mean(0), train_ds.X.std(0) + 1e-8   # train data only

def scores(pred, true):
    err = pred - true
    return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
            "r2": float(1 - (err ** 2).sum() / ((true - true.mean()) ** 2).sum())}

def predict(model, ds):
    model.eval()                      # dropout off
    with torch.no_grad():             # no gradient tracking
        return model(ds.X).clamp(min=0).numpy().ravel()

def fit(model, ds, lr, batch, epochs, patience):
    train_loader = DataLoader(ds, batch_size=batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=2048, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, wait, history = float("inf"), None, 0, []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for X, y in train_loader:
            optimizer.zero_grad()                   # clear old gradients
            pred = model(X)                         # forward pass
            loss = loss_fn(pred / 1000, y / 1000)   # error
            loss.backward()                         # gradients
            optimizer.step()                        # update weights
            total += loss.item() * len(X)
        model.eval()
        with torch.no_grad():
            val = sum(loss_fn(model(X) / 1000, y / 1000).item() * len(X) for X, y in val_loader) / len(val_ds)
        history.append((total / len(ds), val))
        mlflow.log_metrics({"train_loss": history[-1][0], "val_loss": val}, step=epoch)
        if val < best:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:                    # early stopping
                break
    model.load_state_dict(best_state)
    return history

def curve(history, title, path):
    plt.figure(figsize=(7, 4))
    plt.plot([h[0] for h in history], label="train")
    plt.plot([h[1] for h in history], label="validation")
    plt.yscale("log")
    best_epoch = min(range(len(history)), key=lambda i: history[i][1])
    plt.axvline(best_epoch, color="grey", linestyle="--", label="best validation")
    plt.xlabel("epoch"); plt.ylabel("MSE loss (log scale)"); plt.title(title); plt.legend(); plt.tight_layout()
    plt.savefig(path, dpi=130); plt.close()
    mlflow.log_artifact(path)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("solar_forecaster")

# 1. baselines on the test year
truth = test_df.target.values
baselines = {}
for name, column in [("baseline_last_hour", "irradiance_allsky"), ("baseline_yesterday", "irr_yesterday")]:
    with mlflow.start_run(run_name=name):
        baselines[name] = scores(test_df[column].values, truth)
        mlflow.log_metrics({f"test_{k}": v for k, v in baselines[name].items()})

# 2. deliberate overfitting: big network, tiny data, no dropout, no early stopping
with mlflow.start_run(run_name="overfit_demo"):
    small = SolarDataset(train_df.sample(1000, random_state=42))
    mlflow.log_params({"rows": 1000, "layers": 3, "units": 256, "dropout": 0, "lr": 0.005})
    demo = SolarMLP(mean, std, 3, 256, 0.0)
    demo_history = fit(demo, small, 0.005, 64, 120, 10_000)
    curve(demo_history, "Overfitting demo (1,000 rows)", "outputs/overfit_curve.png")

# 3. Optuna search, chosen by VALIDATION loss
best = {"val": float("inf")}
def objective(trial):
    p = {"lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
         "layers": trial.suggest_int("layers", 1, 3),
         "units": trial.suggest_categorical("units", [32, 64, 128]),
         "dropout": trial.suggest_float("dropout", 0.0, 0.3),
         "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512])}
    with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
        mlflow.log_params(p)
        model = SolarMLP(mean, std, p["layers"], p["units"], p["dropout"])
        history = fit(model, train_ds, p["lr"], p["batch_size"], EPOCHS, PATIENCE)
        val = min(h[1] for h in history)
        mlflow.log_metric("best_val_loss", val)
    if val < best["val"]:
        best.update(val=val, model=model, history=history, params=p, trial=trial.number)
    print(f"trial {trial.number}: val={val:.6f} {p}", flush=True)
    return val

with mlflow.start_run(run_name="optuna_search"):
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=TRIALS)

# 4. final model: test set is used only here
with mlflow.start_run(run_name="final_model") as run:
    model = best["model"]
    pred = predict(model, test_ds)
    test = scores(pred, truth)
    mlflow.log_params(best["params"])
    mlflow.log_metrics({f"test_{k}": v for k, v in test.items()})
    curve(best["history"], "Best model loss", "outputs/loss_curve.png")
    sample = test_df[["city", "target_time", "target"]].assign(prediction=pred)
    sample[(sample.city == "Lahore")].head(100).to_csv("outputs/test_sample.csv", index=False)
    mlflow.log_artifact("outputs/test_sample.csv")
    info = mlflow.pytorch.log_model(model, name="model", code_paths=["model.py"], serialization_format="pickle")
    summary = {"model_uri": info.model_uri, "run_id": run.info.run_id, "trials": TRIALS,
               "best_trial": best["trial"], "best_params": best["params"], "best_val_loss": best["val"],
               "test": test, "baselines": baselines,
               "rows": {"train": len(train_ds), "validation": len(val_ds), "test": len(test_ds)},
               "overfit": {"train": demo_history[-1][0], "val_min": min(h[1] for h in demo_history),
                           "val_end": demo_history[-1][1]}}
    with open("outputs/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    mlflow.log_artifact("outputs/summary.json")
print(json.dumps(summary, indent=2))
