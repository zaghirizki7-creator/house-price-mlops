from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from src.utils.logger import get_logger

log = get_logger("preprocessing")


def validate(df, cfg):
    missing = [c for c in cfg["features"] + [cfg["target"]] if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom tidak ada: {missing}")
    if len(df) < cfg["min_rows"]:
        raise ValueError(f"Baris cuma {len(df)}")
    if (df[cfg["target"]] <= 0).any():
        raise ValueError("Ada SalePrice <= 0")
    if (df["GrLivArea"] <= 0).any():
        raise ValueError("Ada GrLivArea <= 0")
    if not df["OverallQual"].between(1, 10).all():
        raise ValueError("OverallQual di luar 1-10")
    log.info("data_validated", extra={"fields": {"rows": len(df)}})
    return df


def split(df, cfg):
    return train_test_split(
        df[cfg["features"]], df[cfg["target"]],
        test_size=cfg["test_size"], random_state=cfg["random_state"],
    )


def build_preprocessor(cfg):
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), cfg["numeric_features"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cfg["categorical_features"]),
    ])