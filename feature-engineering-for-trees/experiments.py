"""Numbers for /blog/feature-engineering-for-trees.

    .venv/Scripts/python.exe feature-engineering-for-trees/experiments.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "3")
import sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import make_column_transformer
from sklearn.datasets import fetch_california_housing, fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import KFold, RepeatedKFold, RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, TargetEncoder

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "data_cache"
lines = []
sys.stdout.reconfigure(encoding="utf-8")
t0 = time.time()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    lines.append(s)


def paired(name, s, base):
    d = s - base
    say(f"{name:28} mean {s.mean():.4f}  diff {d.mean():+.4f} sd {d.std(ddof=1):.4f}  better {int((d < 0).sum())}/{len(d)}")


say("scikit-learn", sklearn.__version__, "| pandas", pd.__version__)

say("\n== 1. y depends on a ratio: raw columns vs ratio column (R2 on 5000 new rows, mean of 5 seeds)")
for n in (200, 1000, 5000, 20000):
    r = {"raw": [], "ratio": []}
    for seed in range(5):
        rng = np.random.default_rng(seed)
        a, b = rng.uniform(1, 10, (2, n + 5000))
        y = a / b + rng.normal(0, 0.2, n + 5000)
        for k, X in (("raw", np.c_[a, b]), ("ratio", np.c_[a, b, a / b])):
            m = HistGradientBoostingRegressor(random_state=0).fit(X[:n], y[:n])
            r[k].append(r2_score(y[n:], m.predict(X[n:])))
    say(f"n={n:6}", {k: round(float(np.mean(v)), 4) for k, v in r.items()})

say("\n== 2. California housing, RMSE in units of 100,000 USD")
X, y = fetch_california_housing(return_X_y=True, as_frame=True, data_home=str(CACHE))
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
say("rows", len(X), "train", len(Xtr), "test", len(Xte))
cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)


def ratios(X):
    return X.assign(bedroom_share=X.AveBedrms / X.AveRooms, rooms_per_person=X.AveRooms / X.AveOccup)


def logs(X):
    return X.assign(log_income=np.log(X.MedInc), log_pop=np.log(X.Population))


def bins(X):
    return X.assign(income_band=np.digitize(X.MedInc, [2, 3, 4, 5, 6]))


def rotate(X):
    return X.assign(lat_plus_lon=X.Latitude + X.Longitude, lat_minus_lon=X.Latitude - X.Longitude)


def cities(X):
    la = np.hypot(X.Latitude - 34.05, X.Longitude + 118.24)
    sf = np.hypot(X.Latitude - 37.77, X.Longitude + 122.42)
    return X.assign(near_city=np.minimum(la, sf))


def everything(X):
    return cities(rotate(bins(logs(ratios(X)))))


def reg(f=None):
    m = HistGradientBoostingRegressor(random_state=42)
    return make_pipeline(FunctionTransformer(f), m) if f else m


def rmse(est, X, y, cv=cv):
    return -cross_val_score(est, X, y, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=5)


base = rmse(reg(), Xtr, ytr)
say(f"{'original 8 columns':28} mean {base.mean():.4f} sd {base.std(ddof=1):.4f}")
for name, f in (("+ log", logs), ("+ income band", bins), ("+ ratios", ratios), ("+ rotated coordinates", rotate), ("+ distance to LA/SF", cities), ("+ all of the above", everything)):
    paired(name, rmse(reg(f), Xtr, ytr), base)

say("\n== 3. Mean price of the map cell: three ways to compute it")


def cell(X):
    return X.assign(cell=X.Latitude.round(1).astype(str) + "_" + X.Longitude.round(1).astype(str))


C = cell(Xtr)
n_cell = C.cell.map(C.cell.value_counts())
say("cells", C.cell.nunique(), "| cells with 1 row", int((C.cell.value_counts() == 1).sum()), "| median rows per cell", float(C.cell.value_counts().median()))
leaky = Xtr.assign(cell_mean=ytr.groupby(C.cell).transform("mean"))
s_leaky = rmse(reg(), leaky, ytr)
paired("A whole training set, before CV", s_leaky, base)


class NoCrossFit(sklearn.base.TransformerMixin, sklearn.base.BaseEstimator):
    def fit(self, X, y):
        self.mean_, self.map_ = y.mean(), y.groupby(X.cell).mean()
        return self

    def transform(self, X):
        return X.drop(columns="cell").assign(cell_mean=X.cell.map(self.map_).fillna(self.mean_))


paired("B in pipeline, no cross fitting", rmse(make_pipeline(FunctionTransformer(cell), NoCrossFit(), HistGradientBoostingRegressor(random_state=42)), Xtr, ytr), base)


def cell_model(f=None):
    enc = make_column_transformer((TargetEncoder(cv=KFold(5, shuffle=True, random_state=0)), ["cell"]), remainder="passthrough")
    steps = [FunctionTransformer(f)] if f else []
    return make_pipeline(*steps, FunctionTransformer(cell), enc, HistGradientBoostingRegressor(random_state=42))


s_cell = rmse(cell_model(), Xtr, ytr)
paired("C TargetEncoder in pipeline", s_cell, base)

m_leaky = reg().fit(leaky, ytr)
te = Xte.assign(cell_mean=cell(Xte).cell.map(ytr.groupby(C.cell).mean()).fillna(ytr.mean()))
say("A on rows never seen (test set): RMSE", round(root_mean_squared_error(yte, m_leaky.predict(te)), 4), "vs its CV", round(s_leaky.mean(), 4))

say("C on the same test set: RMSE", round(root_mean_squared_error(yte, cell_model().fit(Xtr, ytr).predict(Xte)), 4), "vs its CV", round(s_cell.mean(), 4))
say("HistGradientBoosting has feature_importances_:", hasattr(HistGradientBoostingRegressor().fit(Xtr[:500], ytr[:500]), "feature_importances_"))

say("\n== 4. Drop one added group at a time from the full set")
groups = {"log": ["log_income", "log_pop"], "income band": ["income_band"], "ratios": ["bedroom_share", "rooms_per_person"], "rotated": ["lat_plus_lon", "lat_minus_lon"], "near_city": ["near_city"]}
F = everything(Xtr)
full = rmse(reg(), F, ytr)
say(f"full {F.shape[1]} columns {full.mean():.4f}")
for g, cols in groups.items():
    paired(f"without {g}", rmse(reg(), F.drop(columns=cols), ytr), full)
keep = lambda X: cities(rotate(ratios(X)))
s_keep = rmse(reg(keep), Xtr, ytr)
paired("ratios+rotated+city vs full", s_keep, full)

say("\n== 5. Permutation importance on a validation split, with one pure-noise column as reference")
G = everything(Xtr).assign(noise=np.random.default_rng(0).normal(size=len(Xtr)))
a, b, ya, yb = train_test_split(G, ytr, test_size=0.25, random_state=0)
pi = permutation_importance(reg().fit(a, ya), b, yb, scoring="neg_root_mean_squared_error", n_repeats=10, random_state=0)
for c, m, s in sorted(zip(G.columns, pi.importances_mean, pi.importances_std), key=lambda t: -t[1]):
    say(f"{c:18} {m:.4f} +/- {s:.4f}")

say("\n== 6. Adult, AUC (higher is better)")
A, t = fetch_openml("adult", version=2, as_frame=True, return_X_y=True, data_home=str(CACHE))
A, t = A.drop(columns="fnlwgt"), (t == ">50K").astype(int)
Atr, Ate, ttr, tte = train_test_split(A, t, test_size=0.2, stratify=t, random_state=42)
acv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)


def capital(X):
    return X.assign(capital_net=X["capital-gain"] - X["capital-loss"])


def cross(X):
    c = X["education"].astype(str) + "|" + X["marital-status"].astype(str)
    return X.assign(edu_marital=pd.Categorical(c, categories=CROSS))


def hours(X):
    return X.assign(hours_band=np.digitize(X["hours-per-week"], [35, 41, 50]))


CROSS = sorted((Atr["education"].astype(str) + "|" + Atr["marital-status"].astype(str)).unique())
say("cross levels", len(CROSS))
auc = lambda f: cross_val_score(make_pipeline(FunctionTransformer(f), HistGradientBoostingClassifier(random_state=42)), Atr, ttr, cv=acv, scoring="roc_auc", n_jobs=5)
b0 = auc(None)
say(f"{'original 13 columns':28} mean {b0.mean():.4f} sd {b0.std(ddof=1):.4f}")
for name, f in (("+ net capital", capital), ("+ education x marital", cross), ("+ hours band", hours)):
    s = auc(f)
    d = s - b0
    say(f"{name:28} mean {s.mean():.4f}  diff {d.mean():+.5f} sd {d.std(ddof=1):.5f}  better {int((d > 0).sum())}/{len(d)}")

say("\n== 7. Test set, opened once")
combo = rmse(cell_model(keep), Xtr, ytr)
paired("final candidate (keep + cell)", combo, base)
for name, est in (("original", reg()), ("ratios+rotated+city", reg(keep)), ("ratios+rotated+city+cell", cell_model(keep))):
    say(f"{name:28} test RMSE {root_mean_squared_error(yte, est.fit(Xtr, ytr).predict(Xte)):.4f}")
(HERE / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("seconds", round(time.time() - t0, 1))
