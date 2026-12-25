import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset
from config import CITIES

NOW = ["irradiance_allsky", "irradiance_clearsky", "temperature_c", "humidity_pct",
       "wind_speed_ms", "pressure_kpa", "rainfall_mm"]
FEATURES = NOW + ["irr_yesterday", "clear_yesterday", "hour_sin", "hour_cos",
                  "month_sin", "month_cos", "lat", "lon"]

def load_frame(path="data/solar_forecaster.csv"):
    """One row = what we know at hour t. Target = irradiance at hour t+1."""
    df = pd.read_csv(path, parse_dates=["timestamp"]).sort_values(["city", "timestamp"])
    g = df.groupby("city")
    df["target"] = g["irradiance_allsky"].shift(-1)
    df["target_time"] = df["timestamp"] + pd.Timedelta(hours=1)
    # the target hour, one day earlier (t-23)
    df["irr_yesterday"] = g["irradiance_allsky"].shift(23)
    df["clear_yesterday"] = g["irradiance_clearsky"].shift(23)
    for name, value, period in [("hour", df.target_time.dt.hour, 24), ("month", df.target_time.dt.month, 12)]:
        df[f"{name}_sin"] = np.sin(2 * np.pi * value / period)
        df[f"{name}_cos"] = np.cos(2 * np.pi * value / period)
    df["lat"] = df.city.map(lambda c: CITIES[c]["lat"])
    df["lon"] = df.city.map(lambda c: CITIES[c]["lon"])
    df = df.dropna(subset=FEATURES + ["target"])
    return df[df.clear_yesterday > 0]          # daylight hours only

def split(df):
    year = df.target_time.dt.year
    return df[year <= 2022], df[year == 2023], df[year == 2024]

class SolarDataset(Dataset):
    def __init__(self, frame):
        self.X = torch.tensor(frame[FEATURES].values, dtype=torch.float32)
        self.y = torch.tensor(frame[["target"]].values, dtype=torch.float32)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, i):
        return self.X[i], self.y[i]
