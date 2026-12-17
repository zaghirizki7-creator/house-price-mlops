from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from src.data.data_preprocessor import build_preprocessor


def build_model(cfg, params):
    model = RandomForestRegressor(random_state=cfg["random_state"], n_jobs=-1, **params)
    return Pipeline([("preprocess", build_preprocessor(cfg)), ("model", model)])