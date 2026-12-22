import hashlib
import json
import platform
from pathlib import Path

import joblib
import pandas
import sklearn
from sklearn.compose import make_column_transformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

X, target = fetch_openml("adult", version=2, as_frame=True, return_X_y=True)
y = (target == ">50K").astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
model = make_pipeline(
    make_column_transformer(
        ("drop", ["fnlwgt"]), remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas"),
    HistGradientBoostingClassifier(random_state=42),
).fit(X_train, y_train)

out = Path("model")
out.mkdir(exist_ok=True)
joblib.dump(model, out / "model.joblib")

columns = [c for c in X.columns if c != "fnlwgt"]
sample = X_test[columns].head(100)
sample.to_json(out / "sample.json", orient="records")
meta = {
    "sha256": hashlib.sha256((out / "model.joblib").read_bytes()).hexdigest(),
    "python": platform.python_version(),
    "scikit-learn": sklearn.__version__,
    "pandas": pandas.__version__,
    "test_accuracy": round(model.score(X_test, y_test), 4),
    "columns": columns,
    "categories": {
        c: list(X_train[c].cat.categories) for c in X_train.select_dtypes("category")
    },
    "expected": model.predict_proba(sample)[:, 1].tolist(),
}
(out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(meta["test_accuracy"], meta["scikit-learn"])
