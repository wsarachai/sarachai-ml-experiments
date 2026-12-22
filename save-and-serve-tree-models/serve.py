import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from fastapi import FastAPI, HTTPException

folder = Path("model")
meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))

raw = (folder / "model.joblib").read_bytes()
if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
    raise RuntimeError("model file does not match meta.json")
if sklearn.__version__ != meta["scikit-learn"]:
    raise RuntimeError(f"needs scikit-learn {meta['scikit-learn']}")

model = joblib.load(folder / "model.joblib")
columns = meta["columns"]

def predict(rows):
    return model.predict_proba(pd.DataFrame(rows, columns=columns))[:, 1]

sample = json.loads((folder / "sample.json").read_text(encoding="utf-8"))
if not np.allclose(predict(sample), meta["expected"], rtol=0, atol=1e-9):
    raise RuntimeError("model gives different predictions here")

app = FastAPI()

@app.post("/predict")
def predict_one(row: dict):
    missing = [c for c in columns if c not in row]
    unknown = [
        c for c, known in meta["categories"].items()
        if row.get(c) is not None and row[c] not in known
    ]
    if missing or unknown:
        raise HTTPException(422, {"missing": missing, "unknown_value": unknown})
    return {"probability": float(predict([row])[0])}
