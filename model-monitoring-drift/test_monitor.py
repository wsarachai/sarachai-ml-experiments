"""Run monitor.py on the scenarios of experiments.py."""
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from monitor import check, normal_limits

cache = Path(__file__).resolve().parent.parent / "data_cache"
X, y = fetch_openml("adult", version=2, as_frame=True, return_X_y=True, data_home=str(cache))
X = X.drop(columns="fnlwgt")
train, hold = train_test_split(X, test_size=0.5, stratify=y, random_state=42)
limits = normal_limits(train, hold, rows=5000)
week = hold.sample(5000, random_state=1)
broken = week.copy(); broken["capital-gain"] = 0
gaps = week.copy(); gaps.loc[gaps.sample(frac=0.4, random_state=5).index, "marital-status"] = np.nan
for name, w in {"normal": week, "capital-gain = 0": broken, "40% missing": gaps}.items():
    print(name, check(train, w, limits).round(3).to_dict())
false = sum(len(check(train, hold.sample(5000, random_state=9000 + i), limits)) > 0 for i in range(100))
print("undrifted weeks with an alarm:", false, "of 100")
