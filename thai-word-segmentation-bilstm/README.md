# thai-word-segmentation-bilstm

Download the three CoNLL-U files of [UD Thai-TUD](https://github.com/UniversalDependencies/UD_Thai-TUD) (CC BY-SA 4.0)
to `../data_cache/rnn-lstm/tud/` as `tud-train.conllu`, `tud-dev.conllu` and `tud-test.conllu`.

```
python test_segment.py                       # seconds
python demo.py ../data_cache/rnn-lstm/tud    # trains one model, a few minutes on a CPU
python experiments.py run                    # 16 models, one at a time
python experiments.py                        # results.txt
```
