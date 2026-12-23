# lstm-vs-transformer

```
python tiny_transformer.py             # parameter counts, padding and word order checks
python experiments.py baseline tune text recall    # about 4 hours on a laptop CPU; finished runs are skipped
python experiments.py speed            # seconds per training step on this machine; run it a few times
python experiments.py                  # summary -> results.txt
```

`text` needs the Wisesight files, see `../first-thai-lstm`, and reuses the LSTM runs of `../lstm-vs-gru` when they exist.
