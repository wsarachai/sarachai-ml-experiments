# vanishing-gradient-rnn

```
python gradient_by_distance.py                 # seconds
python experiments.py recall plain 40 0        # variant (plain, clip, orthogonal-clip), distance, seed
python experiments.py text                     # needs the Wisesight files, see ../first-thai-lstm
python experiments.py                          # summary, after recall for distances 5 10 20 40 80 and seeds 0-9
```

The recall runs take 5 to 20 seconds each on one CPU thread; several can run at the same time.
