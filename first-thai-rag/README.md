# first-thai-rag

Files expected in `../data_cache/thai-rag/` (not committed):

| file | from | licence |
|---|---|---|
| `xquad.th.json` | https://github.com/google-deepmind/xquad | CC BY-SA 4.0 |
| `e5/model.onnx` (`onnx/model.onnx`), `e5/tokenizer.json` | https://huggingface.co/intfloat/multilingual-e5-small | MIT |
| `iapp-train.parquet` (`experiments.py` only) | https://huggingface.co/datasets/iapp/iapp_wiki_qa_squad | MIT |

```
python first.py ../data_cache/thai-rag/xquad.th.json ../data_cache/thai-rag/e5
python experiments.py
```
