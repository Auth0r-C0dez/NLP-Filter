# Flanora project guide: Trial folder

## What this project does

This project builds a text classifier that reads a short request and predicts one of seven labels: 0, 1, 2, 3, 4, or 5 bedrooms, or unrelated to floor planning. The code can create training examples, train and measure a model, classify new text, and package the trained model for use elsewhere.

## Folder map

```text
F:\\Floor\\Trial\\
├── data_creation_pipeline/       Standalone data generation code and generated splits
│   ├── build_dataset.py          Creates labeled examples and train/val/test splits
│   ├── config.py                 Defines labels and generation rules
│   ├── generators.py             Makes positive examples
│   ├── negatives.py              Makes unrelated and difficult negative examples
│   ├── llm.py                    Real and mock language-model interfaces
│   ├── common.py                 Shared validation, noise, and split helpers
│   └── out_t/, out_m/            Generated data; local, ignored by Git
├── model_processes/              Standalone model, test, train, predict, export code
│   ├── train_tfidf_baseline.py   Updated quantity-aware TF-IDF + Logistic Regression
│   ├── predict_tfidf_baseline.py Loads a saved model and prints JSON results
│   ├── export_model.py           Makes a portable model bundle and checks it
│   └── wandb_logger.py           Optional aggregate-only training metrics logger
├── models/                       Trial's existing model and local reports
│   ├── tfidf_qty_out_t/          Existing updated Trial model (preserved)
│   └── tfidf_qty_out_t_retrained/ Model trained by the organized code here
├── model/                        Reserved for model files managed manually
├── dataset/                      Reserved for datasets managed manually
├── eval_set/real_test.jsonl      Hand-labeled examples reserved for evaluation
├── exports/                      Portable exports, including the new Trial export
├── out_t/, out_m/, ...           Older Trial runs, preserved unchanged
└── NLP-Filter/                   Existing nested copy, preserved unchanged
```

`model/` and `dataset/` are intentionally only placeholders. The usable Trial model and the evaluation/data files remain in their pre-existing locations. Scripts save all paths relative to their own code folder, so commands below work from `F:\\Floor\\Trial` in VS Code's terminal.

## Architecture: how data becomes a prediction

```mermaid
flowchart LR
    A[Generation settings in config.py] --> B[Template examples]
    A --> C[Mock or real LLM examples]
    A --> D[Hard negative examples]
    B --> E[Validation and label checks]
    C --> E
    D --> E
    E --> F[Group train / validation / test split]
    F --> G[Word TF-IDF features]
    F --> H[Character TF-IDF features]
    F --> I[Bedroom count and intent features]
    G --> J[Logistic Regression]
    H --> J
    I --> J
    J --> K[Seven class scores]
    K --> L[Optional hybrid count/intent rules]
    L --> M[JSON prediction]
    J --> N[Metrics, confusion matrices, error reports]
    N --> O[Optional aggregate W&B logging]
    J --> P[Portable export + self-check]
```

### Data creation

The generator creates prompt text with numeric labels. Bedrooms map to IDs 0 through 5; 6 is unrelated to floor plans. It validates each row, adds controlled spelling/case noise, may add distracting numbers, and splits related examples together to reduce near-duplicate leakage between train, validation, and test. With `--no-llm`, generation is offline. With `--mock-llm`, the program exercises the LLM-shaped code path but makes no external model calls. Real generation needs a provider, model configuration, and API credentials.

### Training

The model turns words and character fragments into TF-IDF values. It also parses bedroom-count mentions and gives the classifier explicit count and intent hints. Logistic Regression returns a score for each of the seven labels. Training fits only the training split. Optional tuning uses validation only. The generated test split and `eval_set/real_test.jsonl` are for checking, not model fitting.

The optional hybrid mode adjusts a prediction using the parser: a clear bedroom quantity can set the bedroom label, and commerce-only requests (such as rent or mattresses) can become class 6. JSON output reports both the raw model label and final label so this adjustment is visible.

### Evaluation and exports

Training writes the saved `model.joblib`, metadata, metrics, confusion matrices, and error rows into a model artifact directory. Export code packages the model with the exact custom transformer code it needs, metadata, library versions, file hashes, a command-line predictor, and an 8-prompt self-check. W&B is off unless `--wandb` is provided; the logger sends aggregate scores and confusion counts, not prompts or model files.

## Setup in VS Code

Use PowerShell in the Trial project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r data_creation_pipeline/requirements.txt
pip install -r model_processes/requirements.txt
```

The existing Trial `.venv` can be used if it already has these requirements. Select `.venv\\Scripts\\python.exe` as VS Code's Python interpreter.

## Reproduce and run

```powershell
# Offline checks
python data_creation_pipeline/test_pipeline.py
python model_processes/test_model_processes.py

# Generate offline training data and exercise the mock language-model path
python data_creation_pipeline/build_dataset.py --no-llm --n-total 5000 --out-dir out_t
python data_creation_pipeline/build_dataset.py --mock-llm --n-total 3000 --out-dir out_m

# Train, including the separate hand-labeled evaluation set
python model_processes/train_tfidf_baseline.py --real-eval ../eval_set/real_test.jsonl

# Predict with the newly trained model
python model_processes/predict_tfidf_baseline.py --model-dir ../models/tfidf_qty_out_t_retrained --hybrid "Design a home with two bedrooms and a kitchen."

# Export it; the export script runs its own self-check
python model_processes/export_model.py --model-dir ../models/tfidf_qty_out_t_retrained --out-dir ../exports --name trial_updated
```

All arguments like `../models/...` are resolved from `model_processes/`, not from the terminal's current directory. The commands shown are run at the Trial root.

## Current check results

The organized pipeline generated 5,000 offline rows and 3,000 mock-LLM rows. The new model's generated validation accuracy was 99.62%, generated test accuracy was 99.81%, and real evaluation accuracy was 98.21% over 112 labeled examples. Hybrid accuracy on that real set was 99.11%. These are results on the current small datasets, not a promise of accuracy on all future requests. Add a broader, independently labeled real evaluation set before relying on it in production.

## Repository ownership and what is published

`data_creation_pipeline/` and `model_processes/` are separate Git repositories linked to the existing `Data-Creation` and `Model-Processes` remotes. They publish code and documentation. Generated data, model binaries, exports, secrets, and W&B logs stay local and are ignored. The root `models/`, `eval_set/`, `out_*`, `exports/`, and `NLP-Filter/` folders have been retained.
