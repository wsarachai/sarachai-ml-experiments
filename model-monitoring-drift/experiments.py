"""Numbers for /blog/model-monitoring-drift.

    .venv/Scripts/python.exe model-monitoring-drift/experiments.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import json, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error, roc_auc_score
from sklearn.model_selection import train_test_split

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


def shares(col, edges=None):
    """Share of rows per group; numbers are cut at the reference's deciles, missing values are a group."""
    g = pd.cut(col, edges) if edges is not None else col
    return g.astype(object).where(g.notna(), "missing").value_counts(normalize=True)


def distance(ref, new):
    """Total variation distance: the share of rows that would have to change group."""
    edges = None
    if pd.api.types.is_numeric_dtype(ref):
        edges = np.unique(np.r_[-np.inf, ref.quantile(np.linspace(0.1, 0.9, 9)), np.inf])
    a, b = shares(ref, edges), shares(new, edges)
    return float(a.sub(b, fill_value=0).abs().sum() / 2)


say("scikit-learn", sklearn.__version__, "| pandas", pd.__version__)
A, t = fetch_openml("adult", version=2, as_frame=True, return_X_y=True, data_home=str(CACHE))
A, t = A.drop(columns="fnlwgt"), (t == ">50K").astype(int)
Xtr, Xte, ytr, yte = train_test_split(A, t, test_size=0.5, stratify=t, random_state=42)
model = HistGradientBoostingClassifier(random_state=42).fit(Xtr, ytr)
N = 5000
rng = np.random.default_rng(0)

say("\n== 1. Normal range: distance between the training data and 200 undrifted windows of", N, "rows")
null = {c: [] for c in A}
bias0, mean0 = [], []
pte = pd.Series(model.predict_proba(Xte)[:, 1], index=Xte.index)
for _ in range(200):
    w = Xte.sample(N, random_state=int(rng.integers(1 << 31)))
    for c in A:
        null[c].append(distance(Xtr[c], w[c]))
    mean0.append(pte[w.index].mean())
    bias0.append(pte[w.index].mean() - yte[w.index].mean())
limit = {c: float(np.max(v)) for c, v in null.items()}
say("largest distance seen without drift, per column:", {c: round(v, 3) for c, v in limit.items()})
say("mean prediction range", round(min(mean0), 4), round(max(mean0), 4), "| prediction minus outcome range", round(min(bias0), 4), round(max(bias0), 4))

say("\n== 2. Five simulated weeks")
base = Xte.sample(N, random_state=1)


def take(weight, seed=1):
    return Xte.sample(N, weights=weight, random_state=seed)


def report(name, X, y):
    p = model.predict_proba(X)[:, 1]
    d = {c: distance(Xtr[c], X[c]) for c in A}
    out = {c: round(v, 3) for c, v in sorted(d.items(), key=lambda k: -k[1]) if v > 1.5 * limit[c]}
    say(f"{name:34} acc {accuracy_score(y, p > .5):.4f} AUC {roc_auc_score(y, p):.4f} logloss {log_loss(y, p):.4f} | mean prediction {p.mean():.4f} outcome {y.mean():.4f} | columns out of range {len(out)}: {dict(list(out.items())[:3])}")


report("0 no change", base, yte[base.index])
young = take(np.where(Xte.age < 35, 6.0, 1.0)); report("1 P(X): more people under 35", young, yte[young.index])
mid = take(np.where((Xte["marital-status"] == "Married-civ-spouse"), 6.0, 1.0)); report("2 P(X): more married people", mid, yte[mid.index])
y3 = yte[base.index].copy()
hs = (base["education-num"] <= 10) & (base["hours-per-week"] >= 40) & (y3 == 0)
flip = hs & (np.random.default_rng(3).random(N) < 0.35)
y3[flip] = 1
report("3 P(y|X): new high earners", base, y3)
say("   labels changed:", int(flip.sum()), "of", N)
b4 = base.copy(); b4["capital-gain"] = 0; b4["capital-loss"] = 0
report("4 broken table: capital = 0", b4, yte[base.index])
b5 = base.copy(); b5.loc[b5.sample(frac=0.4, random_state=5).index, "marital-status"] = np.nan
b5["marital-status"] = b5["marital-status"].astype(A["marital-status"].dtype)
report("5 marital-status 40% missing", b5, yte[base.index])

say("\n== 3. False alarms of p-values when nothing changed")
hits, holm, near = [], [], 0
for i in range(200):
    w = Xte.sample(N, random_state=1000 + i)
    ps = []
    for c in A:
        if pd.api.types.is_numeric_dtype(A[c]):
            ps.append(ks_2samp(Xtr[c], w[c]).pvalue)
        else:
            tab = pd.concat([Xtr[c].value_counts(), w[c].value_counts()], axis=1).fillna(0)
            tab = tab[tab.sum(axis=1) > 0]
            ps.append(chi2_contingency(tab)[1])
    hits.append(min(ps) < 0.05); holm.append(min(ps) < 0.05 / len(ps))
say(f"{len(A.columns)} columns, 200 undrifted weeks: at least one p < 0.05 in {np.mean(hits):.3f}; with Holm/Bonferroni {np.mean(holm):.3f}")
for n in (1000, 10000, 1000000):
    r = np.random.default_rng(1)
    a, b = r.normal(0, 1, n), r.normal(0.02, 1, n)
    say(f"a shift of 0.02 standard deviations, n={n:8}: p = {ks_2samp(a, b).pvalue:.2g}")

say("\n== 4. Real change over time: bike rentals, trained on 2011, used in 2012")
B = fetch_openml(data_id=42712, as_frame=True, parser="liac-arff", data_home=str(CACHE)).frame.reset_index(drop=True)
B["count"] = B["count"].astype(float)
B["year"] = B["year"].astype(int); B["month"] = B["month"].astype(int)
F = [c for c in B.columns if c not in ("count", "year")]
old, new = B[B.year == 0], B[B.year == 1]
say("rows 2011:", len(old), "rows 2012:", len(new), "| mean rentals per hour", round(old["count"].mean(), 1), round(new["count"].mean(), 1))
reg = lambda: HistGradientBoostingRegressor(loss="poisson", random_state=42)
stale = reg().fit(old[F], old["count"])
# held-out error inside 2011, as the figure known at launch
i = np.arange(len(old)) // (24 * 7) % 5 == 0
say("MAE on held-out weeks of 2011:", round(mean_absolute_error(old["count"][i], reg().fit(old[F][~i], old["count"][~i]).predict(old[F][i])), 1))
weather = ["weather", "temp", "feel_temp", "humidity", "windspeed", "hour", "weekday", "workingday"]
rows = []
for m in range(1, 13):
    w, o = new[new.month == m], old[old.month == m]
    p = stale.predict(w[F])
    past = pd.concat([old, new[new.month < m]])
    q = reg().fit(past[F + ["year"]], past["count"]).predict(w[F + ["year"]])
    recent = past.tail(24 * 60)
    k = recent["count"].sum() / stale.predict(recent[F]).sum()
    big = max(((c, distance(o[c], w[c])) for c in weather), key=lambda z: z[1])
    rows.append(dict(month=m, pred=p.mean(), actual=w["count"].mean(), ratio=w["count"].mean() / p.mean(), mae=mean_absolute_error(w["count"], p), mae_monthly=mean_absolute_error(w["count"], q), mae_scaled=mean_absolute_error(w["count"], p * (k if m > 1 else 1)), top=f"{big[0]} {big[1]:.2f}"))
R = pd.DataFrame(rows).round(2)
say(R.to_string(index=False))
say("2012 overall: MAE stale", round((R.mae).mean(), 1), "retrained monthly", round(R.mae_monthly.mean(), 1), "stale but rescaled", round(R.mae_scaled.mean(), 1), "| mean actual/predicted", round(R.ratio.mean(), 2))
say("distance of whole years 2011 vs 2012:", {c: round(distance(old[c], new[c]), 3) for c in weather}, "| rentals:", round(distance(old["count"], new["count"]), 3))
R.to_json(HERE / "bike.json", orient="records")
(HERE / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("seconds", round(time.time() - t0, 1))
