import argparse
import sys

import numpy as np
from scipy.stats import ks_2samp

from src.data.data_loader import load_data
from src.data.data_preprocessor import split
from src.utils.config import load_config


def psi(ref, cur, bins=10):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-4, None)
    cur_pct = np.clip(np.histogram(cur, edges)[0] / len(cur), 1e-4, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


parser = argparse.ArgumentParser()
parser.add_argument("--drift", action="store_true")
args = parser.parse_args()

cfg = load_config()
X_train, X_test, _, _ = split(load_data(cfg["data_path"]), cfg)
current = X_test[X_test["YearBuilt"] >= 2000] if args.drift else X_test

n_drift = 0
for col in cfg["numeric_features"]:
    ref, cur = X_train[col].dropna(), current[col].dropna()
    score, p = psi(ref, cur), ks_2samp(ref, cur).pvalue
    status = "DRIFT" if score >= 0.25 else "WASPADA" if score >= 0.1 else "AMAN"
    n_drift += status == "DRIFT"
    print(f"{col:<14} PSI {score:6.3f}  p-value {p:.4f}  {status}")

print(f"\n{n_drift} fitur drift dari {len(current)} baris")
sys.exit(1 if n_drift else 0)