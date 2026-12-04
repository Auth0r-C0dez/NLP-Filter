"""Train and evaluate a seven-class TF-IDF + quantity-feature Logistic Regression baseline.

Features:
  * rule-based bedroom-count parser that follows the project's labeling rules
    (guest rooms / kids rooms count as bedrooms), tolerates typos, and understands
    "2 bedrooms", "bedrooms: 2", "3BHK", "2+1 BHK" and counts summed across mentions
  * headline counts ("3 bedroom layout with master bedroom, guest room") are treated
    as the total, so the breakdown is not added a second time
  * commerce / floor-plan intent cues (rent, price, mattress vs layout, design, ...)
  * parsed count and intent cues are fed to the model as explicit features
  * optional hybrid override (parser count wins; commerce text without a plan cue -> class 6)
  * optional tuning that uses the validation split ONLY
  * rule-only / hybrid diagnostics and per-split error CSVs
"""
import argparse
import csv
import json
import re
from datetime import datetime, timezone
from functools import lru_cache
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import sklearn
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.pipeline import FeatureUnion, Pipeline

import config as cfg

PROJECT_DIR = Path(__file__).resolve().parent
CLASS_IDS = list(range(len(cfg.LABEL_NAMES)))

# --------------------------------------------------------------------------
# Bedroom-count parser (also imported by predict_tfidf_baseline.py)
# --------------------------------------------------------------------------
NUMBER_WORDS = {
    "zero": 0, "no": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12,
}
MAX_REASONABLE = 20
MAX_SKIP = 2          # modifier words allowed between a number and its room word
TOTAL_BUCKETS = 7     # totals 0..5 get a column each, 6 means "6 or more"
EXTRA_FEATURES = 5    # mentioned, multiple, explicit, commerce cue, plan cue

BED_EXACT = {"bed", "beds", "bhk", "bhks", "br", "brs", "bdrm", "bdrms",
             "bedrm", "bedrms"}
BREAKERS = {",", ";", ":", "&", ".", "\n"}

# Headline count followed by a breakdown: "3 bedroom layout with master bedroom, ..."
HEADLINE_NOUNS = {"layout", "layouts", "plan", "plans", "house", "home", "flat",
                  "apartment", "villa", "bungalow", "unit", "design", "floorplan"}
BREAKDOWN_CUES = {"with", "including", "include", "includes", "comprising",
                  "having", "consisting", "containing", "featuring", "has"}

# Intent cues: commerce / sleep text vs floor-plan text
COMMERCE_WORDS = {"rent", "rental", "rented", "renting", "lease", "leasing",
                  "price", "prices", "pricing", "cost", "costs", "buy", "buying",
                  "sale", "sell", "selling", "mortgage", "emi", "brokerage",
                  "broker", "deposit", "mattress", "mattresses", "pillow",
                  "sleep", "sleeping", "insomnia"}
COMMERCE_PHRASES = ("how much", "per month", "near me", "for sale", "for rent",
                    "real estate")
PLAN_WORDS = {"layout", "blueprint", "design", "generate", "draw", "sketch",
              "comprising", "requirements", "architect", "architectural",
              "elevation", "vastu"}
_FLOOR_PLAN_RE = re.compile(r"\bfloor\s*-?\s*plans?\b")

_STOP_BASE = {
    "and", "with", "plus", "or", "in", "on", "of", "for", "at", "to", "by",
    "from", "window", "windows", "floor", "floors", "storey", "story", "sq",
    "sqft", "ft", "feet", "foot", "plot", "area", "budget", "lakh", "lakhs",
    "wide", "north", "south", "east", "west", "side", "door", "room", "bath",
    "bathroom", "toilet", "kitchen", "hall", "study", "office", "garage",
    "balcony", "terrace", "porch", "laundry", "pooja", "servant", "store",
    "utility", "dining", "living", "common", "home",
}
for _room in getattr(cfg, "OTHER_ROOMS", []):
    _STOP_BASE.update(_room.lower().split())

_TOKEN_RE = re.compile(r"\d+\.\d+|\d+|[a-z']+|[,;:&.\n]")
_PLUS_RE = re.compile(r"(\d+)\s*\+\s*(\d+)(?=\s*-?\s*(?:bhk|br|bedroom))")
_SPLIT_BED_RE = re.compile(r"\bbed\s+rooms?\b")


def has_commerce_cue(text):
    lowered = text.lower()
    words = set(re.findall(r"[a-z]+", lowered))
    return bool(words & COMMERCE_WORDS) or any(p in lowered for p in COMMERCE_PHRASES)


def has_plan_cue(text):
    lowered = text.lower()
    return bool(set(re.findall(r"[a-z]+", lowered)) & PLAN_WORDS) or bool(
        _FLOOR_PLAN_RE.search(lowered))


def is_commerce_without_plan(text):
    return has_commerce_cue(text) and not has_plan_cue(text)


def _osa(a, b):
    """Optimal-string-alignment edit distance (insert, delete, substitute, swap)."""
    la, lb = len(a), len(b)
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[la][lb]


@lru_cache(maxsize=None)
def _is_bed_head(tok):
    """'bedroom', 'bhk', 'br', ... including up to two typos in 'bedroom(s)'."""
    if tok in BED_EXACT:
        return True
    if len(tok) < 5 or tok[0] != "b":
        return False
    return min(_osa(tok, "bedroom"), _osa(tok, "bedrooms")) <= 2


@lru_cache(maxsize=None)
def _is_room_word(tok):
    if not 3 <= len(tok) <= 7:
        return False
    return min(_osa(tok, "room"), _osa(tok, "rooms")) <= 1


@lru_cache(maxsize=None)
def _is_guest_or_kids(tok):
    """Words that turn a plain 'room' into a bedroom (guest room, kids room, ...)."""
    t = tok.replace("'", "")
    if len(t) < 3:
        return False
    if t in ("kid", "kids"):
        return True
    if min(_osa(t, w) for w in ("guest", "guests", "kids")) <= 1:
        return True
    return min(_osa(t, w) for w in ("children", "childrens")) <= 2


def _is_stop(tok):
    return tok in _STOP_BASE or tok.rstrip("s") in _STOP_BASE


def _number(tok):
    if tok.isdigit():
        value = int(tok)
        return value if value <= MAX_REASONABLE else None
    return NUMBER_WORDS.get(tok)


def _tokenize(text):
    text = text.lower().replace("\u2019", "'").replace("\u2011", "-")
    text = _SPLIT_BED_RE.sub(
        lambda m: "bedrooms" if m.group(0).endswith("s") else "bedroom", text)
    text = _PLUS_RE.sub(lambda m: str(int(m.group(1)) + int(m.group(2))), text)
    return _TOKEN_RE.findall(text)


def _quantity(tokens, i):
    """Quantity attached to the bedroom word at position i, or None if unstated."""
    # "bedrooms: 3" style
    if i + 2 < len(tokens) and tokens[i + 1] == ":":
        value = _number(tokens[i + 2])
        if value is not None:
            return value
    # "3 master bedrooms" style: look back over at most MAX_SKIP modifier words
    skipped = 0
    for j in range(i - 1, -1, -1):
        tok = tokens[j]
        if tok in BREAKERS:
            break
        value = _number(tok)
        if value is not None:
            return value
        if _is_stop(tok) or _is_bed_head(tok):
            break
        skipped += 1
        if skipped > MAX_SKIP:
            break
    return None


def extract_bedrooms(text):
    """Return (total_bedrooms, mention_count, explicit_number_count).

    If a headline count ("3 bedroom layout") is followed by a breakdown
    ("with master bedroom, guest room"), the headline is the total and the
    breakdown mentions are not added again.
    """
    tokens = _tokenize(text)
    found = []  # (token index, quantity, explicit?)
    for i, tok in enumerate(tokens):
        is_head = _is_bed_head(tok) or (
            i > 0 and _is_room_word(tok) and _is_guest_or_kids(tokens[i - 1]))
        if not is_head:
            continue
        qty = _quantity(tokens, i)
        found.append((i, 1 if qty is None else qty, qty is not None))

    mentions = len(found)
    explicit = sum(1 for _, _, was_explicit in found if was_explicit)
    total = sum(qty for _, qty, _ in found)

    for i, _, was_explicit in found:
        if was_explicit and i + 1 < len(tokens) and tokens[i + 1] in HEADLINE_NOUNS:
            cue = next((k for k in range(i + 2, len(tokens))
                        if tokens[k] in BREAKDOWN_CUES), None)
            if cue is not None and any(pos > cue for pos, _, _ in found):
                total = sum(qty for pos, qty, _ in found if pos < cue)
            break
    return total, mentions, explicit


def hybrid_label(model_label, text):
    """Rule safety net: commerce text with no plan cue -> class 6, else parser count wins."""
    if model_label == cfg.NOT_RELATED_ID:
        return model_label
    if is_commerce_without_plan(text):
        return cfg.NOT_RELATED_ID
    total, mentions, _ = extract_bedrooms(text)
    if mentions > 0:
        return min(total, cfg.MAX_BEDROOM_CLASS)
    return model_label


def hybrid_predictions(model, texts):
    return [hybrid_label(label, text)
            for text, label in zip(texts, model.predict(texts).tolist())]


class QuantityFeatures(BaseEstimator, TransformerMixin):
    """Sparse features: parsed bedroom count plus commerce / floor-plan intent cues."""

    def __init__(self, weight=3.0):
        self.weight = weight

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = np.zeros((len(X), TOTAL_BUCKETS + EXTRA_FEATURES), dtype=np.float64)
        for index, text in enumerate(X):
            total, mentions, explicit = extract_bedrooms(text)
            rows[index, min(total, TOTAL_BUCKETS - 1)] = 1.0
            rows[index, TOTAL_BUCKETS] = 1.0 if mentions else 0.0
            rows[index, TOTAL_BUCKETS + 1] = 1.0 if mentions > 1 else 0.0
            rows[index, TOTAL_BUCKETS + 2] = 1.0 if explicit else 0.0
            rows[index, TOTAL_BUCKETS + 3] = 1.0 if has_commerce_cue(text) else 0.0
            rows[index, TOTAL_BUCKETS + 4] = 1.0 if has_plan_cue(text) else 0.0
        return sparse.csr_matrix(rows * self.weight)


# --------------------------------------------------------------------------
# Data + model helpers
# --------------------------------------------------------------------------
def project_path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_DIR / path).resolve()


def load_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            text, label = row.get("text"), row.get("label")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{path}:{line_number}: text must be a non-empty string")
            if isinstance(label, bool) or not isinstance(label, int) or label not in CLASS_IDS:
                raise ValueError(f"{path}:{line_number}: label must be an integer from 0 to 6")
            rows.append((text, label))
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def make_model(seed, c_value, min_df, qty_weight, use_char, class_weight):
    parts = [
        ("word", TfidfVectorizer(lowercase=True, strip_accents="unicode",
                                 ngram_range=(1, 3), min_df=min_df,
                                 max_features=200_000, sublinear_tf=True,
                                 token_pattern=r"(?u)\b\w+\b")),
    ]
    if use_char:
        parts.append(("character", TfidfVectorizer(
            analyzer="char_wb", lowercase=True, ngram_range=(3, 5),
            min_df=min_df, max_features=250_000, sublinear_tf=True)))
    parts.append(("quantity", QuantityFeatures(weight=qty_weight)))
    return Pipeline([
        ("features", FeatureUnion(parts)),
        ("classifier", LogisticRegression(C=c_value, max_iter=3000, solver="lbfgs",
                                          class_weight=class_weight,
                                          random_state=seed)),
    ])


def evaluate(model, rows):
    texts = [text for text, _ in rows]
    y_true = [label for _, label in rows]
    y_pred = model.predict(texts).tolist()
    y_hybrid = [hybrid_label(label, text) for text, label in zip(texts, y_pred)]
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_IDS)
    hybrid_matrix = confusion_matrix(y_true, y_hybrid, labels=CLASS_IDS)
    report = classification_report(y_true, y_pred, labels=CLASS_IDS,
                                   target_names=cfg.LABEL_NAMES,
                                   output_dict=True, zero_division=0)
    return {
        "row_count": len(rows),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=CLASS_IDS,
                                   average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=CLASS_IDS,
                                      average="weighted", zero_division=0)),
        "hybrid_accuracy": float(accuracy_score(y_true, y_hybrid)),
        "hybrid_macro_f1": float(f1_score(y_true, y_hybrid, labels=CLASS_IDS,
                                          average="macro", zero_division=0)),
        "per_class": {str(label): report[name]
                      for label, name in enumerate(cfg.LABEL_NAMES)},
        "confusion_matrix": matrix.tolist(),
        "hybrid_confusion_matrix": hybrid_matrix.tolist(),
        "confusion_matrix_axes": {
            "rows": "actual label ID (0 through 6)",
            "columns": "predicted label ID (0 through 6)",
            "label_names": cfg.LABEL_NAMES,
        },
    }


def rule_only_accuracy(rows):
    """Accuracy of 'parsed count -> class' on rows whose label is 0-5 (no ML)."""
    scored = [(min(extract_bedrooms(text)[0], cfg.MAX_BEDROOM_CLASS), label)
              for text, label in rows if label != cfg.NOT_RELATED_ID]
    if not scored:
        return None
    return float(sum(pred == label for pred, label in scored) / len(scored))


def write_confusion_csv(path, matrix):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["actual\\predicted", *CLASS_IDS])
        for label, row in zip(CLASS_IDS, matrix):
            writer.writerow([label, *row])


def write_error_csv(path, model, rows):
    """Model-only errors, hybrid errors, and rows where the rule parser alone is wrong."""
    texts = [text for text, _ in rows]
    probabilities = model.predict_proba(texts)
    predictions = probabilities.argmax(axis=1)
    classes = list(model.classes_)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["kind", "text", "actual", "predicted", "confidence",
                         "parsed_bedrooms"])
        for (text, label), pred_index, scores in zip(rows, predictions, probabilities):
            predicted = int(classes[pred_index])
            parsed = extract_bedrooms(text)[0]
            if predicted != label:
                writer.writerow(["model", text, label, predicted,
                                 f"{scores[pred_index]:.3f}", parsed])
            hybrid = hybrid_label(predicted, text)
            if hybrid != label:
                writer.writerow(["hybrid", text, label, hybrid,
                                 f"{scores[pred_index]:.3f}", parsed])
            if label != cfg.NOT_RELATED_ID and min(parsed, cfg.MAX_BEDROOM_CLASS) != label:
                writer.writerow(["parser", text, label, "", "", parsed])


def tune(args, train_rows, val_rows):
    """Pick C and quantity weight by validation macro-F1 only."""
    c_grid, weight_grid = [0.5, 2.0, 8.0, 32.0], [3.0, 6.0, 10.0]
    train_texts = [text for text, _ in train_rows]
    train_labels = [label for _, label in train_rows]
    best, table = None, []
    for c_value, weight in product(c_grid, weight_grid):
        model = make_model(args.seed, c_value, args.min_df, weight,
                           not args.no_char, args.class_weight)
        model.fit(train_texts, train_labels)
        score = evaluate(model, val_rows)["macro_f1"]
        table.append({"C": c_value, "qty_weight": weight, "val_macro_f1": score})
        print(f"  tune C={c_value:<6} qty_weight={weight:<5} val macro-F1={score:.4f}")
        if best is None or score > best[0]:
            best = (score, c_value, weight, model)
    return best[1], best[2], best[3], table


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="jdataset",
                        help="folder with train.jsonl, val.jsonl, and test.jsonl")
    parser.add_argument("--model-dir", default=None,
                        help="artifact output folder (defaults to a dataset-specific models folder)")
    parser.add_argument("--real-eval", default=None,
                        help="optional separate JSONL evaluation file; never used for fitting or tuning")
    parser.add_argument("--seed", type=int, default=cfg.SEED)
    parser.add_argument("--c", type=float, default=2.0,
                        help="inverse regularization strength (ignored with --tune)")
    parser.add_argument("--qty-weight", type=float, default=3.0,
                        help="scale of the bedroom-count features (ignored with --tune)")
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--no-char", action="store_true",
                        help="drop character n-grams (faster, less typo-robust)")
    parser.add_argument("--class-weight", default=None, choices=[None, "balanced"])
    parser.add_argument("--tune", action="store_true",
                        help="grid-search C and quantity weight on the validation split only")
    parser.add_argument("--train-all", action="store_true",
                        help="fit the final saved model on train + validation + test after reporting holdout metrics")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.c <= 0:
        raise ValueError("--c must be greater than 0")
    if args.min_df < 1:
        raise ValueError("--min-df must be at least 1")
    if args.qty_weight < 0:
        raise ValueError("--qty-weight must not be negative")

    data_dir = project_path(args.data_dir)
    train_path, val_path, test_path = (data_dir / name for name in
                                       ("train.jsonl", "val.jsonl", "test.jsonl"))
    for path in (train_path, val_path, test_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required dataset split not found: {path}")
    train_rows, val_rows, test_rows = (load_jsonl(path) for path in
                                      (train_path, val_path, test_path))
    missing = sorted(set(CLASS_IDS) - {label for _, label in train_rows})
    if missing:
        raise ValueError(f"Training split is missing label IDs: {missing}")

    default_model_name = (
        "tfidf_qty_jdataset_all" if data_dir.name == "jdataset" and args.train_all else
        "tfidf_qty_jdataset" if data_dir.name == "jdataset" else
        f"tfidf_logreg_{data_dir.name}"
    )
    model_dir = (project_path(args.model_dir) if args.model_dir else
                 PROJECT_DIR / "models" / default_model_name)
    model_dir.mkdir(parents=True, exist_ok=True)

    tuning_table = None
    if args.tune:
        print("Tuning on the validation split only...")
        c_value, qty_weight, model, tuning_table = tune(args, train_rows, val_rows)
        print(f"Selected C={c_value}, qty_weight={qty_weight}")
    else:
        c_value, qty_weight = args.c, args.qty_weight
        model = make_model(args.seed, c_value, args.min_df, qty_weight,
                           not args.no_char, args.class_weight)
        model.fit([text for text, _ in train_rows], [label for _, label in train_rows])

    selection_model = model
    model_path = model_dir / "model.joblib"
    metrics = {
        "model": "word_char_tfidf_plus_quantity_features_logistic_regression",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "data_dir": str(data_dir),
        "training_file": str(train_path),
        "parameters": {"seed": args.seed, "C": c_value, "qty_weight": qty_weight,
                       "min_df": args.min_df, "max_iter": 3000,
                       "word_ngrams": [1, 3],
                       "character_ngrams": None if args.no_char else [3, 5],
                       "class_weight": args.class_weight},
        "tuning_table": tuning_table,
        "rule_only_accuracy_labels_0_to_5": {
            "validation": rule_only_accuracy(val_rows),
            "test": rule_only_accuracy(test_rows),
        },
        "splits": {
            "train": {"row_count": len(train_rows),
                      "label_counts": {str(i): sum(label == i for _, label in train_rows)
                                       for i in CLASS_IDS}},
            "validation": evaluate(model, val_rows),
            "test": evaluate(model, test_rows),
        },
        "real_evaluation": None,
    }
    final_training_rows = train_rows + val_rows + test_rows if args.train_all else train_rows
    metrics["final_model_training"] = {
        "mode": "all_splits" if args.train_all else "train_split",
        "row_count": len(final_training_rows),
        "files": [str(train_path), str(val_path), str(test_path)] if args.train_all else [str(train_path)],
        "includes_validation": bool(args.train_all),
        "includes_test": bool(args.train_all),
        "validation_test_metrics_note": (
            "Validation and test metrics were measured with the selection model fit on train.jsonl "
            "before the final all-splits refit." if args.train_all else
            "Validation and test rows were not used to fit the saved model."
        ),
    }
    if args.train_all:
        print(f"Refitting final model on all {len(final_training_rows)} labeled rows...")
        model = make_model(args.seed, c_value, args.min_df, qty_weight,
                           not args.no_char, args.class_weight)
        model.fit([text for text, _ in final_training_rows],
                  [label for _, label in final_training_rows])
    real_rows = None
    if args.real_eval:
        real_path = project_path(args.real_eval)
        if real_path in {train_path.resolve(), val_path.resolve(), test_path.resolve()}:
            raise ValueError("--real-eval must be separate from train/val/test data")
        real_rows = load_jsonl(real_path)
        missing_real = sorted(set(CLASS_IDS) - {label for _, label in real_rows})
        metrics["real_evaluation"] = {
            "file": str(real_path),
            "note": "Evaluation only; these rows were not used for fitting or model selection.",
            "missing_label_ids": missing_real,
            "rule_only_accuracy_labels_0_to_5": rule_only_accuracy(real_rows),
            **evaluate(model, real_rows),
        }

    for split, rows in (("validation", val_rows), ("test", test_rows)):
        write_confusion_csv(model_dir / f"confusion_matrix_{split}.csv",
                            metrics["splits"][split]["confusion_matrix"])
        write_confusion_csv(model_dir / f"confusion_matrix_{split}_hybrid.csv",
                            metrics["splits"][split]["hybrid_confusion_matrix"])
        write_error_csv(model_dir / f"errors_{split}.csv", selection_model, rows)
    if metrics["real_evaluation"]:
        write_confusion_csv(model_dir / "confusion_matrix_real_evaluation.csv",
                            metrics["real_evaluation"]["confusion_matrix"])
        write_confusion_csv(model_dir / "confusion_matrix_real_evaluation_hybrid.csv",
                            metrics["real_evaluation"]["hybrid_confusion_matrix"])
        write_error_csv(model_dir / "errors_real_evaluation.csv", model, real_rows)

    joblib.dump(model, model_path)

    metadata = {
        "model_type": metrics["model"],
        "model_file": model_path.name,
        "feature_module": "train_tfidf_baseline",
        "label_names": {str(i): name for i, name in enumerate(cfg.LABEL_NAMES)},
        "input_field": "text",
        "prediction_field": "label",
        "training_data": str(train_path),
        "training_data_files": metrics["final_model_training"]["files"],
        "training_row_count": metrics["final_model_training"]["row_count"],
        "training_mode": metrics["final_model_training"]["mode"],
        "validation_and_test_used_for_final_fit": bool(args.train_all),
        "real_evaluation_used_for_training": False,
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved model and reports to: {model_dir}")
    if args.train_all:
        print("Validation/test scores above are from the train-only selection model; the saved final model includes those splits.")
    for split in ("validation", "test"):
        report = metrics["splits"][split]
        print(f"{split:12} model accuracy={report['accuracy']:.4f} macro-F1={report['macro_f1']:.4f}"
              f" | hybrid accuracy={report['hybrid_accuracy']:.4f} macro-F1={report['hybrid_macro_f1']:.4f}")
    rule = metrics["rule_only_accuracy_labels_0_to_5"]
    print(f"rule-only parser accuracy (labels 0-5): val={rule['validation']:.4f} test={rule['test']:.4f}")
    if metrics["real_evaluation"]:
        report = metrics["real_evaluation"]
        print(f"real eval    model accuracy={report['accuracy']:.4f} macro-F1={report['macro_f1']:.4f}"
              f" | hybrid accuracy={report['hybrid_accuracy']:.4f} macro-F1={report['hybrid_macro_f1']:.4f}")


if __name__ == "__main__":
    # Re-import under the module name so the pickled model references
    # `train_tfidf_baseline.QuantityFeatures` (loadable by the predict script)
    # instead of `__main__.QuantityFeatures`.
    import train_tfidf_baseline
    train_tfidf_baseline.main()