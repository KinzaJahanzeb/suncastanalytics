"""For the live demo: tensor shapes of one batch, then predictions from the logged model."""
import json
import mlflow, torch
from torch.utils.data import DataLoader
from data import SolarDataset, load_frame, split

summary = json.load(open("outputs/summary.json"))
mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.pytorch.load_model(summary["model_uri"]).eval()
train_df, val_df, test_df = split(load_frame())
print("rows train/val/test:", len(train_df), len(val_df), len(test_df))

loader = DataLoader(SolarDataset(train_df), batch_size=summary["best_params"]["batch_size"], shuffle=True)
X, y = next(iter(loader))
print("batch X", list(X.shape), "y", list(y.shape))
with torch.no_grad():
    h = (X - model.mean) / model.std
    for layer in model.net:
        h = layer(h)
        print(f"{str(layer):55s} -> {list(h.shape)}")
    ds = SolarDataset(test_df.sample(5, random_state=1))
    pred = model(ds.X).clamp(min=0)
for p, t in zip(pred.ravel().tolist(), ds.y.ravel().tolist()):
    print(f"predicted {p:7.1f}   actual {t:7.1f}  W/m2")
