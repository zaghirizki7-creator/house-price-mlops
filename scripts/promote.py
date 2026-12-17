import requests
from mlflow import MlflowClient

from src.utils.config import load_config

cfg = load_config()
name = cfg["model_name"]
client = MlflowClient(tracking_uri=cfg["tracking_uri"])


def mae(alias):
    mv = client.get_model_version_by_alias(name, alias)
    return mv.version, client.get_run(mv.run_id).data.metrics["mae"]


old, old_mae = mae("champion")
new, new_mae = mae("challenger")
print(f"champion v{old} MAE {old_mae:.0f} | challenger v{new} MAE {new_mae:.0f}")

if new_mae < old_mae:
    client.set_registered_model_alias(name, "previous", old)
    client.set_registered_model_alias(name, "champion", new)
    requests.post("http://localhost:8000/admin/reload", timeout=60).raise_for_status()
    print(f"[OK] champion sekarang v{new}")
else:
    print("[DITOLAK] challenger tidak lebih baik")