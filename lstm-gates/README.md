# lstm-gates

```
python lstm_step.py                          # seconds
python experiments.py recall default 40 0    # variant (default, bias1, bias3), distance, seed
python experiments.py text default           # and bias1; needs the Wisesight files, see ../first-thai-lstm
python experiments.py                        # summary, after recall for distances 20 40 80 and seeds 0-9
```

A recall run takes from under a minute to a few minutes on one CPU thread, depending on the distance and the load.
