"""Numbers for /blog/first-tabular-model: one complete run on Adult, from split to test set.

    .venv/Scripts/python.exe first-tabular-model/experiments.py
"""
import sys, time
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.compose import make_column_transformer
from sklearn.datasets import fetch_openml
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "data_cache"
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


sys.stdout.reconfigure(encoding="utf-8")
t0 = time.time()
say("scikit-learn", sklearn.__version__, "| pandas", pd.__version__)
X, target = fetch_openml("adult", version=2, as_frame=True, return_X_y=True, data_home=str(CACHE))
y = (target == ">50K").astype(int)
say("rows, columns:", X.shape, "| positive share:", round(y.mean(), 4))
say("dtypes:", X.dtypes.astype(str).value_counts().to_dict())
say("missing:", X.isna().sum()[lambda s: s > 0].to_dict())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
say("train/test:", len(X_train), len(X_test), "| positive:", round(y_train.mean(), 4), round(y_test.mean(), 4))


def build():
    prepare = make_column_transformer(("drop", ["fnlwgt"]), remainder="passthrough", verbose_feature_names_out=False)
    prepare.set_output(transform="pandas")
    return make_pipeline(prepare, HistGradientBoostingClassifier(random_state=42))


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, est in (("baseline", DummyClassifier(strategy="most_frequent")), ("model", build())):
    r = cross_validate(est, X_train, y_train, cv=cv, scoring=["accuracy", "roc_auc"], return_train_score=True)
    for m in ("accuracy", "roc_auc"):
        t = r[f"test_{m}"]
        say(f"CV {name:8} {m:8} mean {t.mean():.4f} sd {t.std(ddof=1):.4f} folds {[round(float(v), 4) for v in t]} train {r[f'train_{m}'].mean():.4f}")

# Error analysis uses out-of-fold predictions on the training rows, so the test set stays closed.
oof = cross_val_predict(build(), X_train, y_train, cv=cv)
tn, fp, fn, tp = confusion_matrix(y_train, oof).ravel()
say("OOF tn fp fn tp:", tn, fp, fn, tp, "| accuracy", round(accuracy_score(y_train, oof), 4), "precision", round(precision_score(y_train, oof), 4), "recall", round(recall_score(y_train, oof), 4))
e = X_train.assign(y=y_train, pred=oof)
g = e[e.y == 1].groupby("education", observed=True).agg(positives=("y", "size"), found=("pred", "sum"))
g["recall"] = (g.found / g.positives).round(3)
g["share_positive"] = e.groupby("education", observed=True).y.mean().round(3)
say("OOF recall by education:\n" + g.sort_values("positives", ascending=False).to_string())

model = build().fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
pred = model.predict(X_test)
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
say("trees:", model[-1].n_iter_)
say("TEST accuracy", round(accuracy_score(y_test, pred), 4), "baseline", round(1 - y_test.mean(), 4), "roc_auc", round(roc_auc_score(y_test, proba), 4))
say("TEST tn fp fn tp:", tn, fp, fn, tp, "| precision", round(precision_score(y_test, pred), 4), "recall", round(recall_score(y_test, pred), 4))

row = X_test.iloc[[0]]
say("one row:", row.iloc[0].to_dict(), "| P(>50K)", round(float(model.predict_proba(row)[0, 1]), 4), "| truth", int(y_test.iloc[0]))
(HERE / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("seconds", round(time.time() - t0, 1))
