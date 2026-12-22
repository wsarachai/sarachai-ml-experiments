"""cross_version.py save|load <tag>: write artifacts with this environment, or read those written by <tag>."""
import pickle, sys, warnings

import joblib, numpy as np, sklearn, skops.io as sio
from model_def import OUT, build, data

mode, tag = sys.argv[1:3]
Xtr, Xte, ytr, yte = data()
if mode == "save":
    m = build().fit(Xtr, ytr)
    joblib.dump(m, OUT / f"{tag}.joblib")
    sio.dump(m, OUT / f"{tag}.skops")
    np.save(OUT / f"{tag}.npy", m.predict_proba(Xte)[:, 1])
    print("saved with scikit-learn", sklearn.__version__)
else:
    want = np.load(OUT / f"{tag}.npy")
    for kind in ("joblib", "skops"):
        f = OUT / f"{tag}.{kind}"
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            stage = "load"
            try:
                m = joblib.load(f) if kind == "joblib" else sio.load(f, trusted=sio.get_untrusted_types(file=f))
                stage = "predict"
                got = m.predict_proba(Xte)[:, 1]
                res = f"predicts, max difference {np.abs(got - want).max():.2e}"
            except Exception as e:
                res = f"{stage} fails: {type(e).__name__}: {str(e)[:160]}"
        print(f"{tag} -> scikit-learn {sklearn.__version__} via {kind}: {res} | warnings {sorted({x.category.__name__ for x in w})}")
