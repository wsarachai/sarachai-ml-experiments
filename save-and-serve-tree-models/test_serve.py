"""Run save_model.py first. Calls the service without opening a port."""
import json
from fastapi.testclient import TestClient
import serve

c = TestClient(serve.app)
row = json.loads(open("model/sample.json", encoding="utf-8").read())[0]
r = c.post("/predict", json=row)
print("good row       ", r.status_code, r.json(), "expected", serve.meta["expected"][0])
print("unknown value  ", (r := c.post("/predict", json={**row, "occupation": "Astronaut"})).status_code, r.json())
print("missing column ", (r := c.post("/predict", json={k: v for k, v in row.items() if k != "age"})).status_code, r.json())
print("missing value  ", (r := c.post("/predict", json={**row, "occupation": None})).status_code, r.json())
