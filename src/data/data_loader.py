import hashlib

import pandas as pd

from src.utils.config import ROOT
from src.utils.logger import get_logger

log = get_logger("data")


def load_data(path):
    df = pd.read_csv(ROOT / path)
    log.info("data_loaded", extra={"fields": {"rows": len(df), "columns": df.shape[1]}})
    return df


def file_hash(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()[:12]