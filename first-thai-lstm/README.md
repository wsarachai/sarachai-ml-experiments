# first-thai-lstm

Data: put `pos.txt`, `neu.txt`, `neg.txt` and `q.txt` from
[wisesight-sentiment](https://github.com/PyThaiNLP/wisesight-sentiment) (CC0) in `../data_cache/rnn-lstm/wisesight/`.

```
python train.py                      # one word-level model
python experiments.py run chars 0    # one run; variants: chars, padding, words; seeds 0 1 2
python experiments.py                # baselines and the summary, after the runs
```

Use the CPU build of PyTorch: `pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu`.
On a laptop CPU the nine runs, three at a time, took about 50 minutes.
