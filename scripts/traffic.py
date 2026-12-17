import argparse
import time

import requests

from src.data.data_loader import load_data
from src.utils.config import load_config

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=200)
parser.add_argument("--drift", action="store_true")
args = parser.parse_args()

cfg = load_config()
rows = load_data(cfg["data_path"])[cfg["features"]].dropna().sample(args.n, replace=True)
if args.drift:
    rows["GrLivArea"] = (rows["GrLivArea"] * 1.5).astype(int)

for i, row in enumerate(rows.to_dict(orient="records")):
    if i % 20 == 0:
        row["OverallQual"] = 99  # sengaja salah, harus dibalas 422
    requests.post("http://localhost:8000/predict", json=row, timeout=10)
    time.sleep(0.2)
print(f"{args.n} request terkirim")