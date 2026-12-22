# rag-evaluation

`site_ranks.json` holds the rank of the first correct article for 56 questions asked to the sarachai.com index
(2026-12-08), before and after limiting each article to two chunks. `null` = not in the first six.

```
python compare.py site_ranks.json
python experiments.py
```

`experiments.py` also needs the files and cached vectors made by [`../first-thai-rag`](../first-thai-rag/).
