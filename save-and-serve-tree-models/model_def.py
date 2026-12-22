"""Data and pipeline shared by every script in this folder (the model of /blog/first-tabular-model)."""
from pathlib import Path

from sklearn.compose import make_column_transformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "data_cache"
OUT = HERE / "artifacts"
OUT.mkdir(exist_ok=True)


def data():
    X, t = fetch_openml("adult", version=2, as_frame=True, return_X_y=True, data_home=str(CACHE))
    return train_test_split(X, (t == ">50K").astype(int), test_size=0.2, stratify=t, random_state=42)


def build():
    prepare = make_column_transformer(("drop", ["fnlwgt"]), remainder="passthrough", verbose_feature_names_out=False)
    prepare.set_output(transform="pandas")
    return make_pipeline(prepare, HistGradientBoostingClassifier(random_state=42))
