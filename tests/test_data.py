import pytest

from src.data.data_loader import load_data
from src.data.data_preprocessor import split, validate
from src.utils.config import load_config

cfg = load_config()


def test_data_valid():
    validate(load_data(cfg["data_path"]), cfg)


def test_harga_negatif_ditolak():
    df = load_data(cfg["data_path"])
    df.loc[0, "SalePrice"] = -1
    with pytest.raises(ValueError):
        validate(df, cfg)


def test_split_tanpa_target():
    X_train, X_test, _, _ = split(load_data(cfg["data_path"]), cfg)
    assert "SalePrice" not in X_train.columns
    assert len(X_test) > 0