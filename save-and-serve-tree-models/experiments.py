"""Numbers for /blog/save-and-serve-tree-models. Needs the packages in requirements.txt of this folder.

    python save-and-serve-tree-models/experiments.py
"""
import io, json, os, pickle, subprocess, sys, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "4")
import joblib, lightgbm, numpy as np, onnxruntime, pandas as pd, skl2onnx, sklearn, skops, skops.io as sio, xgboost
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from model_def import CACHE, HERE, OUT, build, data

lines = []
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    lines.append(s)


def ms(f, n=20):
    t = []
    for _ in range(n):
        a = time.perf_counter(); f(); t.append(time.perf_counter() - a)
    return round(1000 * float(np.median(t)), 1)


def attempt(name, f):
    try:
        say(name, "->", f())
    except Exception as e:
        say(name, "-> fails:", type(e).__name__, str(e).replace("\n", " ")[:260])


say("scikit-learn", sklearn.__version__, "| skops", skops.__version__, "| skl2onnx", skl2onnx.__version__, "| onnxruntime", onnxruntime.__version__, "| xgboost", xgboost.__version__, "| lightgbm", lightgbm.__version__)
Xtr, Xte, ytr, yte = data()
m = build().fit(Xtr, ytr)
want = m.predict_proba(Xte)[:, 1]

say("\n== 1. Same environment, three formats")
joblib.dump(m, OUT / "m.joblib"); pickle.dump(m, open(OUT / "m.pkl", "wb"), protocol=5); sio.dump(m, OUT / "m.skops")
types = sio.get_untrusted_types(file=OUT / "m.skops")
say("skops asks about:", types)
for name, load in (("joblib", lambda: joblib.load(OUT / "m.joblib")), ("pkl", lambda: pickle.load(open(OUT / "m.pkl", "rb"))), ("skops", lambda: sio.load(OUT / "m.skops", trusted=types))):
    d = np.abs(load().predict_proba(Xte)[:, 1] - want).max()
    say(f"{name:7} {os.path.getsize(OUT / f'm.{name}') / 1024:7.0f} KB  load {ms(load)} ms  max difference {d}")

say("\n== 2. A pickle runs code while loading")


class Payload:
    def __reduce__(self):
        return print, ("this line was printed by the file, before any model existed",)


buf = io.BytesIO(); joblib.dump(Payload(), buf); buf.seek(0)
say("joblib.load returns", joblib.load(buf))

say("\n== 3. Model saved without its preparation")
cats = Xtr.select_dtypes("category").columns.tolist()
as_str = lambda X: X[cats].astype(object).where(X[cats].notna(), "missing")
num = [c for c in Xtr.columns if c not in cats and c != "fnlwgt"]
enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(as_str(Xtr))
mat = lambda X, e: np.c_[X[num].to_numpy(float), e.transform(as_str(X))]
bare = HistGradientBoostingClassifier(random_state=42).fit(mat(Xtr, enc), ytr)
say("encoder of the training data:  accuracy", round(bare.score(mat(Xte, enc), yte), 4), "AUC", round(roc_auc_score(yte, bare.predict_proba(mat(Xte, enc))[:, 1]), 4))
for size in (1, 10, 100, 1000):
    p = np.concatenate([bare.predict_proba(mat(b, OrdinalEncoder().fit(as_str(b))))[:, 1] for b in (Xte.iloc[i:i + size] for i in range(0, 1000, size))])
    right = bare.predict_proba(mat(Xte.iloc[:1000], enc))[:, 1]
    say(f"encoder refitted on batches of {size:4}: accuracy {accuracy_score(yte.iloc[:1000], p > .5):.4f} (correct encoder {accuracy_score(yte.iloc[:1000], right > .5):.4f}), decisions changed {np.mean((p > .5) != (right > .5)):.3f}, error raised: none")

say("\n== 4. One JSON request")
req = json.loads(Xte.iloc[[0]].drop(columns="fnlwgt").to_json(orient="records"))[0]
say("request", req, "expected", round(want[0], 6))
attempt("without fnlwgt", lambda: m.predict_proba(pd.DataFrame([req]))[0, 1])
full = json.loads(Xte.iloc[[0]].to_json(orient="records"))[0]
attempt("text columns as they arrive", lambda: round(m.predict_proba(pd.DataFrame([full]))[0, 1], 6))
recs = json.loads(Xte.iloc[:1000].to_json(orient="records"))
dtypes = Xtr.dtypes.to_dict()
attempt("1000 requests one by one, text as it arrives: max difference", lambda: max(abs(m.predict_proba(pd.DataFrame([r]))[0, 1] - w) for r, w in zip(recs, want)))
attempt("1000 requests one by one, astype(training dtypes): max difference", lambda: max(abs(m.predict_proba(pd.DataFrame([r]).astype(dtypes))[0, 1] - w) for r, w in zip(recs, want)))
bad = {**full, "education": "PhD"}
attempt("unknown education 'PhD', text", lambda: round(m.predict_proba(pd.DataFrame([bad]))[0, 1], 6))
attempt("unknown education 'PhD', astype", lambda: round(m.predict_proba(pd.DataFrame([bad]).astype(dtypes))[0, 1], 6))
attempt("same with education missing", lambda: round(m.predict_proba(pd.DataFrame([{**full, 'education': None}]).astype(dtypes))[0, 1], 6))
attempt("columns in another order: max difference", lambda: np.abs(m.predict_proba(Xte[Xte.columns[::-1]])[:, 1] - want).max())
one = pd.DataFrame([full]).astype(dtypes)
say("one prediction takes", ms(lambda: m.predict_proba(one), 100), "ms; 1000 rows together", ms(lambda: m.predict_proba(Xte.iloc[:1000])), "ms")

say("\n== 5. XGBoost and LightGBM native files")
A = Xtr.drop(columns="fnlwgt"); B = Xte.drop(columns="fnlwgt")
x = xgboost.XGBClassifier(enable_categorical=True, random_state=0, n_jobs=4).fit(A, ytr)
for ext in ("ubj", "json"):
    x.save_model(OUT / f"x.{ext}")
    y2 = xgboost.XGBClassifier(); y2.load_model(OUT / f"x.{ext}")
    say(f"XGBoost {ext}: {os.path.getsize(OUT / f'x.{ext}') / 1024:.0f} KB, max difference {np.abs(y2.predict_proba(B)[:, 1] - x.predict_proba(B)[:, 1]).max()}")
l = lightgbm.LGBMClassifier(random_state=0, verbose=-1, n_jobs=4).fit(A, ytr)
l.booster_.save_model(OUT / "l.txt")
say(f"LightGBM txt: {os.path.getsize(OUT / 'l.txt') / 1024:.0f} KB, max difference {np.abs(lightgbm.Booster(model_file=OUT / 'l.txt').predict(B) - l.predict_proba(B)[:, 1]).max():.2e}")

say("\n== 6. ONNX")
from skl2onnx import to_onnx
attempt("Adult pipeline with native categories", lambda: len(to_onnx(m, Xtr.iloc[:1]).SerializeToString()))
C, cy = fetch_california_housing(return_X_y=True, data_home=str(CACHE))
Ca, Cb, ca, cb = train_test_split(C, cy, test_size=0.2, random_state=42)
h = HistGradientBoostingRegressor(random_state=42).fit(Ca, ca)
onx = to_onnx(h, Ca[:1].astype(np.float32))
(OUT / "h.onnx").write_bytes(onx.SerializeToString()); joblib.dump(h, OUT / "h.joblib")
sess = onnxruntime.InferenceSession(OUT / "h.onnx", providers=["CPUExecutionProvider"])
nm = sess.get_inputs()[0].name
o = sess.run(None, {nm: Cb.astype(np.float32)})[0].ravel(); s = h.predict(Cb)
d = np.abs(o - s)
say(f"numeric model: {(OUT / 'h.onnx').stat().st_size / 1024:.0f} KB (joblib {(OUT / 'h.joblib').stat().st_size / 1024:.0f} KB), rows {len(d)}, max difference {d.max():.6f}, rows above 1e-5: {(d > 1e-5).sum()}")
f32 = np.abs(h.predict(Cb.astype(np.float32).astype(float)) - s)
say(f"same rows rounded to float32 inside scikit-learn: max difference {f32.max():.6f}, rows above 1e-5: {(f32 > 1e-5).sum()}")
from sklearn.metrics import root_mean_squared_error as rmse
say(f"test RMSE: scikit-learn {rmse(cb, s):.4f}, ONNX {rmse(cb, o):.4f}")
h32 = HistGradientBoostingRegressor(random_state=42).fit(Ca.astype(np.float32), ca)
s32 = onnxruntime.InferenceSession(to_onnx(h32, Ca[:1].astype(np.float32)).SerializeToString(), providers=["CPUExecutionProvider"])
o32, p32 = s32.run(None, {s32.get_inputs()[0].name: Cb.astype(np.float32)})[0].ravel(), h32.predict(Cb.astype(np.float32))
d32 = np.abs(o32 - p32)
say(f"trained on float32: max difference {d32.max():.6f}, rows above 1e-5: {(d32 > 1e-5).sum()}, test RMSE {rmse(cb, p32):.4f}")
r1 = Cb[:1]
say("one row: scikit-learn", ms(lambda: h.predict(r1), 200), "ms, onnxruntime", round(1000 * float(np.median([(lambda a: (sess.run(None, {nm: r1.astype(np.float32)}), time.perf_counter() - a)[1])(time.perf_counter()) for _ in range(200)])), 3), "ms")

(HERE / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
