# rag-security

```
python try_security.py
python experiments.py
```

Both scripts use the model and vectors made by [`../first-thai-rag`](../first-thai-rag/). `try_security.py` uses made-up
documents with a harmless planted instruction; no language model is called. `experiments.py` compares filtering by
permission before and after the search and finishes in under a minute.
