# thai-bm25-tokenization

BM25 on Thai text cut in different ways. Data files: see [`../first-thai-rag`](../first-thai-rag/).

```
python compare_cuts.py ../data_cache/thai-rag/xquad.th.json
python experiments.py
```

`experiments.py` also uses the vectors cached by `../first-thai-rag/experiments.py`. The neural tokenizer takes about a
minute per setting; its output is cached. To fill the cache side by side, run `python experiments.py "openthai long"`,
`"openthai short"` and `"openthai minimal"` in separate terminals first.
