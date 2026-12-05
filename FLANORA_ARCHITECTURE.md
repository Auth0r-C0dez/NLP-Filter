# Flanora classifier: root project guide

This guide describes the code at the top level of `F:\Floor\Trial`. The root trainer and predictor work with the current `jdataset` folder. Other copies of the code elsewhere in the project are not needed to run these commands.

## Simple project map

```text
F:\Floor\Trial\
├── build_dataset.py, config.py, generators.py, negatives.py, common.py, llm.py
│   └── Data-generation code (creates training examples and split files)
├── jdataset/
│   ├── train.jsonl       14,829 labeled examples
│   ├── val.jsonl          2,161 labeled examples
│   └── test.jsonl         2,159 labeled examples
├── train_tfidf_baseline.py  Fits and measures the seven-class model
├── predict_tfidf_baseline.py Loads the saved model and predicts prompt text
├── models/
│   ├── tfidf_qty_out_t/          Previous model, preserved
│   └── tfidf_qty_jdataset_all/   New model trained on all 19,149 jdataset rows
└── eval_set/real_test.jsonl      Separate human-written evaluation examples
```

The training and prediction scripts, reports, and model files stay in the root project. A trained model consists of `model.joblib`, `metadata.json`, and `metrics.json` plus confusion matrices and error reports. The model code uses word TF-IDF, character TF-IDF, explicit bedroom-count/intent features, and Logistic Regression to select one of seven classes.

## How the training flow works

```mermaid
flowchart LR
    A[jdataset/train.jsonl] --> B[Selection model]
    B --> C[Validation metrics]
    B --> D[Test metrics]
    E[jdataset/val.jsonl] --> C
    F[jdataset/test.jsonl] --> D
    A --> G[Final all-splits fit]
    E --> G
    F --> G
    G --> H[models/tfidf_qty_jdataset_all/model.joblib]
    H --> I[Single prompt prediction]
    H --> J[Text file or JSONL batch prediction]
    K[eval_set/real_test.jsonl] --> L[Final model evaluation]
    H --> L
```

The optional `--train-all` mode first fits a selection model using only `train.jsonl` and reports validation and test scores from that model. It then fits the saved final model on all rows in train, validation, and test. This uses all 19,149 labeled examples while keeping those earlier metrics honest: they are not independent performance scores for the final all-data model. The separate human-written `eval_set/real_test.jsonl` is excluded from training and is evaluated with the saved final model.

## Run in VS Code

Open `F:\Floor\Trial` as the VS Code folder. Create/activate `.venv` and install requirements if needed:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Train the model using every labeled example in `jdataset`:

```powershell
python train_tfidf_baseline.py --data-dir jdataset --train-all --real-eval eval_set/real_test.jsonl
```

The result is saved under `models/tfidf_qty_jdataset_all`. The previous `models/tfidf_qty_out_t` model is not overwritten.

Predict a new prompt using the default model:

```powershell
python predict_tfidf_baseline.py --hybrid "Design a home with two bedrooms and a kitchen."
```

For a batch, pass one prompt per line in a text file, or JSONL rows with a `text` field. Save the results as JSON Lines:

```powershell
python predict_tfidf_baseline.py --input-file prompts.txt --output-file predictions.jsonl
python predict_tfidf_baseline.py --input-file jdataset/test.jsonl --input-format jsonl --output-file predictions.jsonl
```

When JSONL rows have a `label`, outputs also include `actual_label` and `correct`. The file format can be chosen with `--input-format text` or `--input-format jsonl`; `auto` detects a `.jsonl` suffix.

## Most recent run

The final saved model lists `training_mode: all_splits` and `training_row_count: 19149` in its metadata. Its separate human evaluation had 99.11% raw accuracy and 100% accuracy after hybrid rules on 112 examples. Results from a small evaluation set can vary on new requests; add independently labeled examples as the intended use grows.

For model labels, options, outputs, and troubleshooting, see [TFIDF_LOGISTIC_BASELINE.md](TFIDF_LOGISTIC_BASELINE.md).
