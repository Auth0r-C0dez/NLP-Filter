# Bedroom-count text classifier

This root project creates training examples and trains a seven-class classifier for text requests about floor plans. The root training and prediction scripts now use the labeled data in `jdataset/` by default.

## Train with all labeled rows

Open this folder in VS Code, activate `.venv`, then run:

```powershell
python train_tfidf_baseline.py --data-dir jdataset --train-all --real-eval eval_set/real_test.jsonl
```

The command fits the final saved model on all rows from `train.jsonl`, `val.jsonl`, and `test.jsonl` (19,149 rows in the current `jdataset`). It writes a separate artifact under `models/tfidf_qty_jdataset_all/`, so existing model artifacts remain intact. Validation and test metrics are reported from a selection model fit on `train.jsonl` before the final all-data fit; they are not independent metrics for the final artifact. The optional real evaluation file is not used for fitting.

## Predict

A single prompt:

```powershell
python predict_tfidf_baseline.py --hybrid "Design a home with two bedrooms and a kitchen."
```

The predictor uses `models/tfidf_qty_jdataset_all/` by default. You can classify prompts in a text file (one prompt per line) or dataset-format JSONL file and save JSONL results:

```powershell
python predict_tfidf_baseline.py --input-file prompts.txt --output-file predictions.jsonl
python predict_tfidf_baseline.py --input-file jdataset/test.jsonl --output-file predictions.jsonl
```

For JSONL input, each row must have a non-empty `text` field. If it also has a `label` from 0 through 6, that label and a `correct` field are included in the prediction output. `--input-format text` and `--input-format jsonl` can override automatic format detection.

See [TFIDF_LOGISTIC_BASELINE.md](TFIDF_LOGISTIC_BASELINE.md) for the model, data format, and complete local run instructions. All changes for this task are confined to the root files; no GitHub push is part of this workflow.
