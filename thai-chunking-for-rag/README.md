# thai-chunking-for-rag

```
python try_chunks.py
python experiments.py
```

`experiments.py` uses the data files and `q.npy` made by [`../first-thai-rag`](../first-thai-rag/). The first run embeds
fourteen sets of chunks and takes several minutes; everything is cached in `../data_cache/thai-rag/chunks/`. To fill
the cache in parts, pass names, for example `python experiments.py chars-400 sentences-400+lead`.
