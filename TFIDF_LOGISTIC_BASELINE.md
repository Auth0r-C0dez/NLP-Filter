# TF-IDF + Logistic Regression: training and prediction

## What the classifier does

The classifier reads a short request and predicts one of seven labels: 0 to 5 bedrooms, or unrelated to floor planning (label 6). It combines word TF-IDF features, character TF-IDF features, a typo-tolerant bedroom-count parser, and explicit quantity/intent features in a Logistic Regression model. The optional `--hybrid` prediction mode applies the count and commerce rules after the model prediction.

## Dataset format

The default source folder is `jdataset/`. It must contain `train.jsonl`, `val.jsonl`, and `test.jsonl`. Each non-empty JSONL row needs a non-empty string `text` and an integer `label` from 0 to 6; additional fields are ignored. The current folder contains 14,829 train rows, 2,161 validation rows, and 2,159 test rows.

## Set up in VS Code

Open the project root in VS Code and run this in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Select `.venv\Scripts\python.exe` in VS Code. If the environment already exists, install any missing requirements with `pip install -r requirements.txt`.

## Train the final model on all three splits

```powershell
python train_tfidf_baseline.py --data-dir jdataset --train-all --real-eval eval_set/real_test.jsonl
```

`--train-all` first measures validation/test metrics with a selection model fit only on `train.jsonl`. Then it refits the final saved model on all 19,149 labeled rows across train, validation, and test. The output goes to `models/tfidf_qty_jdataset_all/`; this keeps existing model folders unchanged. `metrics.json` records the exact training mode, row count, and files.

Because validation and test rows are included in the final fit, their reported scores are not independent scores for that final model. They describe the train-only selection model before the final refit. `eval_set/real_test.jsonl` is not included in training and is evaluated using the saved all-data model. Keep that human-written set separate from model tuning.

Without `--train-all`, the script uses only `train.jsonl` for fitting and saves validation/test metrics as held-out evaluations. `--tune` selects `C` and quantity-feature weight using validation data; it can be combined with `--train-all`, in which case the selected settings are refit on all three splits.

The saved artifact includes `model.joblib`, `metadata.json`, `metrics.json`, confusion matrices, and error reports. Keep `train_tfidf_baseline.py` alongside the artifact because the saved model refers to its custom feature transformer.

## Predict one or more prompts

The predictor defaults to the new all-data artifact after training:

```powershell
python predict_tfidf_baseline.py --hybrid "Design a home with two bedrooms and a kitchen."
python predict_tfidf_baseline.py --model-dir models/tfidf_qty_jdataset_all "3BHK layout with a kitchen"
```

The result is JSON with the predicted class, confidence, parsed count, and top three classes.

## Predict from a file

A plain text file contains one prompt per line. A JSONL file uses the same format as the dataset and needs a `text` field on every row. Format is detected from the `.jsonl` extension, or can be specified explicitly.

```powershell
python predict_tfidf_baseline.py --input-file prompts.txt --output-file predictions.jsonl
python predict_tfidf_baseline.py --input-file jdataset/test.jsonl --input-format jsonl --output-file predictions.jsonl
```

When a JSONL row has a `label`, each result also contains `actual_label` and `correct`. Prediction outputs are JSONL when `--output-file` is provided, with one result per line.

## Reading metrics and common errors

Accuracy is the share of exact class matches. Macro-F1 averages the F1 score of each of the seven classes equally. Confusion matrix rows are actual labels and columns are predicted labels.

If a split file is missing, check that `--data-dir` points to the folder containing all three split files. If a model artifact is missing during prediction, train first or pass the correct `--model-dir`. Only load joblib model artifacts created by this project, because joblib uses Python pickle internally.
