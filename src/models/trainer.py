import argparse
import subprocess
import sys
import time

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.data.data_loader import file_hash, load_data
from src.data.data_preprocessor import split, validate
from src.models.model import build_model
from src.utils.config import load_config
from src.utils.logger import get_logger

log = get_logger("trainer")


class QualityGateError(Exception):
    pass


def evaluate(model, X, y):
    pred = model.predict(X)
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(root_mean_squared_error(y, pred)),
        "r2": float(r2_score(y, pred)),
    }


def git_sha():
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int)
    parser.add_argument("--max-depth", type=int)
    args = parser.parse_args()

    cfg = load_config()
    params = dict(cfg["model"])
    if args.n_estimators:
        params["n_estimators"] = args.n_estimators
    if args.max_depth:
        params["max_depth"] = args.max_depth

    df = validate(load_data(cfg["data_path"]), cfg)
    X_train, X_test, y_train, y_test = split(df, cfg)

    mlflow.set_tracking_uri(cfg["tracking_uri"])
    mlflow.set_experiment(cfg["experiment"])
    name = cfg["model_name"]

    try:
        with mlflow.start_run(run_name=f"rf{params['n_estimators']}-depth{params['max_depth']}"):
            mlflow.log_params({**params, "random_state": cfg["random_state"], "test_size": cfg["test_size"]})
            mlflow.set_tags({"git_sha": git_sha(), "data_hash": file_hash(cfg["data_path"])})

            log.info("training_started", extra={"fields": params})
            start = time.perf_counter()
            pipe = build_model(cfg, params).fit(X_train, y_train)
            metrics = evaluate(pipe, X_test, y_test)
            mlflow.log_metrics(metrics)
            log.info("training_finished", extra={"fields": {
                **metrics, "duration_s": round(time.perf_counter() - start, 2)}})

            if metrics["mae"] > cfg["max_mae"]:
                raise QualityGateError(f"MAE {metrics['mae']:.0f} > batas {cfg['max_mae']}")

            info = mlflow.sklearn.log_model(
                pipe,
                name="model",
                registered_model_name=name,
                signature=infer_signature(X_train, pipe.predict(X_train)),
                skops_trusted_types=["sklearn.tree._tree.Tree", "numpy.dtype"],
            )
    except QualityGateError as err:
        log.error("quality_gate_failed", extra={"fields": {"reason": str(err)}})
        return 1

    client = MlflowClient()
    version = info.registered_model_version
    client.set_registered_model_alias(name, "challenger", version)
    if "champion" not in client.get_registered_model(name).aliases:
        client.set_registered_model_alias(name, "champion", version)
    log.info("model_registered", extra={"fields": {"version": version}})
    return 0


if __name__ == "__main__":
    sys.exit(main())