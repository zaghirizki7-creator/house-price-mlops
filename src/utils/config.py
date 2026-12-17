import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config():
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text())
    cfg["tracking_uri"] = os.getenv("MLFLOW_TRACKING_URI", cfg["tracking_uri"])
    cfg["features"] = cfg["numeric_features"] + cfg["categorical_features"]
    return cfg