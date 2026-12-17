import requests
from mlflow import MlflowClient

from src.utils.config import load_config

cfg = load_config()
name = cfg["model_name"]
client = MlflowClient(tracking_uri=cfg["tracking_uri"])

previous = client.get_model_version_by_alias(name, "previous").version
client.set_registered_model_alias(name, "champion", previous)
requests.post("http://localhost:8000/admin/reload", timeout=60).raise_for_status()
print(f"[OK] rollback, champion kembali ke v{previous}")