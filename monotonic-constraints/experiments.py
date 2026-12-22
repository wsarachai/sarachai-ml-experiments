"""Numbers for /blog/monotonic-constraints.

    .venv/Scripts/python.exe monotonic-constraints/experiments.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "3")
import json, sys, time, warnings
from pathlib import Path

import catboost, lightgbm, sklearn, xgboost
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing, fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import roc_auc_score, root_mean_squared_error
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold, cross_val_score, train_test_split

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "data_cache"
lines = []
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
t0 = time.time()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    lines.append(s)


def curves(predict, X, col, grid):
    """One row per observation: prediction as `col` walks along `grid`, everything else fixed."""
    R = X.loc[X.index.repeat(len(grid))].copy()
    R[col] = np.tile(grid, len(X)).astype(float)
    return np.asarray(predict(R)).reshape(len(X), len(grid))


def violations(c, sign=1):
    step = np.diff(c, axis=1) * sign
    fall = (np.maximum.accumulate(c * sign, axis=1) - c * sign).max(axis=1)
    return f"rows with a wrong-way step {np.mean((step < -1e-6).any(axis=1)):.3f}, median largest fall {np.median(fall):.4f}, max {fall.max():.4f}"


say("scikit-learn", sklearn.__version__, "| xgboost", xgboost.__version__, "| lightgbm", lightgbm.__version__, "| catboost", catboost.__version__)

say("\n== 1. Hand example: one tree, x1 constrained to increase")
H = pd.DataFrame({"x1": [0, 0, 1, 1], "x2": [0, 1, 0, 1]}, dtype=float)
hy = np.array([1.0, 5.0, 6.0, 4.0])
kw = dict(max_iter=1, learning_rate=1.0, min_samples_leaf=1, early_stopping=False)
for name, cst in (("free", None), ("constrained", [1, 0])):
    say(name, HistGradientBoostingRegressor(monotonic_cst=cst, **kw).fit(H, hy).predict(H).round(4).tolist(), "targets", hy.tolist())

say("\n== 2. True effect is increasing, noisy data: RMSE against the noise-free truth, mean of 10 seeds")
for n in (100, 300, 1000, 10000):
    r = {"free": [], "constrained": []}
    for seed in range(10):
        rng = np.random.default_rng(seed)
        Z = rng.uniform(0, 1, (n + 3000, 2))
        truth = 3 * Z[:, 0] ** 2 + np.sin(6 * Z[:, 1])
        ty = truth + rng.normal(0, 1, len(Z))
        for k, cst in (("free", None), ("constrained", [1, 0])):
            m = HistGradientBoostingRegressor(random_state=0, monotonic_cst=cst).fit(Z[:n], ty[:n])
            r[k].append(root_mean_squared_error(truth[n:], m.predict(Z[n:])))
    a, b = np.array(r["free"]), np.array(r["constrained"])
    say(f"n={n:6} free {a.mean():.4f} constrained {b.mean():.4f} change {(b.mean() / a.mean() - 1) * 100:+.1f}% better {int((b < a).sum())}/10")

say("\n== 3. California housing (RMSE, 100,000 USD)")
X, y = fetch_california_housing(return_X_y=True, as_frame=True, data_home=str(CACHE))
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
hgb = lambda **k: HistGradientBoostingRegressor(random_state=42, **k)
rmse = lambda m: -cross_val_score(m, Xtr, ytr, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=5)
base = rmse(hgb())
say(f"{'free':34} {base.mean():.4f}")
geo = [["Latitude", "Longitude"]] + [[c] for c in X.columns[:6]]
idx = [[X.columns.get_loc(c) for c in g] for g in geo]
specs = {
    "MedInc up": dict(monotonic_cst={"MedInc": 1}),
    "MedInc down (wrong)": dict(monotonic_cst={"MedInc": -1}),
    "HouseAge up (a guess)": dict(monotonic_cst={"HouseAge": 1}),
    "location apart from the rest": dict(interaction_cst=idx),
    "no interactions at all": dict(interaction_cst="no_interactions"),
}
for name, k in specs.items():
    s = rmse(hgb(**k))
    d = s - base
    say(f"{name:34} {s.mean():.4f} diff {d.mean():+.4f} sd {d.std(ddof=1):.4f} better {int((d < 0).sum())}/15")

grid = np.quantile(Xtr.MedInc, np.linspace(0.01, 0.99, 50))
S = Xte.sample(1000, random_state=0)
free, up = hgb().fit(Xtr, ytr), hgb(monotonic_cst={"MedInc": 1}).fit(Xtr, ytr)
cf, cu = curves(free.predict, S, "MedInc", grid), curves(up.predict, S, "MedInc", grid)
say("free        ", violations(cf))
say("average curve of the free model: wrong-way steps", int((np.diff(cf.mean(axis=0)) < -1e-6).sum()), "of 49")
say("constrained ", violations(cu))
say("TEST free", round(root_mean_squared_error(yte, free.predict(Xte)), 4), "constrained", round(root_mean_squared_error(yte, up.predict(Xte)), 4))
fall = (np.maximum.accumulate(cf, axis=1) - cf).max(axis=1)
i = int(np.argsort(fall)[int(0.9 * len(fall))])
say("figure row (90th percentile of falls):", S.iloc[i].round(2).to_dict(), "largest fall", round(float(fall[i]), 4))
json.dump({"grid": grid.tolist(), "free": cf[i].tolist(), "up": cu[i].tolist()}, open(HERE / "curve.json", "w"))

say("\n-- interaction: is the shape of the MedInc curve the same for every row?")
apart = hgb(interaction_cst=idx).fit(Xtr, ytr)
for name, m in (("free", free), ("location apart", apart)):
    c = curves(m.predict, S, "MedInc", grid)
    say(f"{name:16} spread of (curve minus its first point) across rows, at the last grid point: {np.std(c[:, -1] - c[:, 0]):.6f}")

say("\n== 4. The same constraint in the other libraries")
P = {"n_jobs": 4}
libs = {
    "XGBoost": lambda c: xgboost.XGBRegressor(random_state=0, **P, **({"monotone_constraints": {"MedInc": 1}} if c else {})),
    "LightGBM": lambda c: lightgbm.LGBMRegressor(random_state=0, verbose=-1, **P, **({"monotone_constraints": [1] + [0] * 7} if c else {})),
    "CatBoost": lambda c: catboost.CatBoostRegressor(random_seed=0, verbose=0, thread_count=4, iterations=300, allow_writing_files=False, **({"monotone_constraints": {"MedInc": 1}} if c else {})),
    "RandomForest": lambda c: RandomForestRegressor(100, random_state=0, max_features=1 / 3, **P, **({"monotonic_cst": [1] + [0] * 7} if c else {})),
}
for name, make in libs.items():
    for c in (False, True):
        m = make(c).fit(Xtr, ytr)
        say(f"{name:12} {'constrained' if c else 'free':12} test RMSE {root_mean_squared_error(yte, m.predict(Xte)):.4f} |", violations(curves(m.predict, S, "MedInc", grid)))

say("\n== 4b. Why does a correct constraint cost accuracy here? (paired CV)")
nod = Xtr.drop(columns="MedInc")
s = -cross_val_score(hgb(), nod, ytr, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=5)
say(f"HistGB without MedInc at all        {s.mean():.4f}")
down = hgb(monotonic_cst={"MedInc": -1}).fit(Xtr, ytr)
c = curves(down.predict, S, "MedInc", grid)
say("HistGB MedInc down: average prediction at first/last grid point", c.mean(axis=0)[[0, -1]].round(4).tolist(), "| free", cf.mean(axis=0)[[0, -1]].round(4).tolist(), "| up", cu.mean(axis=0)[[0, -1]].round(4).tolist())
for it in (100, 300, 1000):
    a, b = rmse(hgb(max_iter=it)), rmse(hgb(max_iter=it, monotonic_cst={"MedInc": 1}))
    say(f"HistGB max_iter={it:5} free {a.mean():.4f} up {b.mean():.4f} diff {(b - a).mean():+.4f} better {int(((b - a) < 0).sum())}/15")
lgb = lambda **k: lightgbm.LGBMRegressor(random_state=0, verbose=-1, n_jobs=3, **k)
a = rmse(lgb())
say(f"LightGBM free          {a.mean():.4f}")
for meth in ("basic", "intermediate", "advanced"):
    est = lgb(monotone_constraints=[1] + [0] * 7, monotone_constraints_method=meth)
    b = rmse(est)
    est.fit(Xtr, ytr)
    say(f"LightGBM {meth:13} {b.mean():.4f} diff {(b - a).mean():+.4f} better {int(((b - a) < 0).sum())}/15 | test {root_mean_squared_error(yte, est.predict(Xte)):.4f} |", violations(curves(est.predict, S, "MedInc", grid)))
cat = lambda c: catboost.CatBoostRegressor(random_seed=0, verbose=0, thread_count=3, iterations=300, allow_writing_files=False, **({"monotone_constraints": "(1,0,0,0,0,0,0,0)"} if c else {}))  # a string, so sklearn can clone it
a, b = rmse(cat(False)), rmse(cat(True))
say(f"CatBoost free {a.mean():.4f} up {b.mean():.4f} diff {(b - a).mean():+.4f} better {int(((b - a) < 0).sum())}/15")

say("\n== 5. Adult: age is not monotone, and a duplicate column gets around the constraint (AUC)")
A, t = fetch_openml("adult", version=2, as_frame=True, return_X_y=True, data_home=str(CACHE))
A, t = A.drop(columns="fnlwgt"), (t == ">50K").astype(int)
Atr, Ate, ttr, tte = train_test_split(A, t, test_size=0.2, stratify=t, random_state=42)
acv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
clf = lambda **k: HistGradientBoostingClassifier(random_state=42, **k)
auc = lambda m, X: cross_val_score(m, X, ttr, cv=acv, scoring="roc_auc", n_jobs=5)
b0 = auc(clf(), Atr)
say(f"{'free':34} {b0.mean():.4f}")
for name, cst in (("education-num up", {"education-num": 1}), ("education-num, hours up", {"education-num": 1, "hours-per-week": 1}), ("age up (wrong)", {"age": 1})):
    s = auc(clf(monotonic_cst=cst), Atr)
    d = s - b0
    say(f"{name:34} {s.mean():.4f} diff {d.mean():+.5f} better {int((d > 0).sum())}/15")
band = pd.cut(Atr.age, [16, 25, 35, 45, 55, 65, 90])
say("share >50K by age:", ttr.groupby(band, observed=True).mean().round(3).to_dict())

names = Atr.drop_duplicates("education").set_index("education-num")["education"].astype(str).sort_index()
Q = Ate.sample(1000, random_state=0)
for label, drop in (("both education columns", False), ("education-num only", True)):
    Xa = Atr.drop(columns="education") if drop else Atr
    m = clf(monotonic_cst={"education-num": 1}).fit(Xa, ttr)
    P_ = []
    for num, nm in names.items():
        q = Q.assign(**{"education-num": num})
        if drop:
            q = q.drop(columns="education")
        else:
            q["education"] = pd.Categorical([nm] * len(q), categories=Atr["education"].cat.categories)
        P_.append(m.predict_proba(q)[:, 1])
    s = auc(clf(monotonic_cst={"education-num": 1}), Xa)
    say(f"{label:26} AUC {s.mean():.4f} |", violations(np.array(P_).T))
(HERE / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("seconds", round(time.time() - t0, 1))
