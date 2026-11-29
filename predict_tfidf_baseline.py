"""Predict bedroom-count classes with a saved TF-IDF + quantity-feature baseline."""
import argparse
import json
import sys
from pathlib import Path

import joblib

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

# Importing this module is required so joblib can unpickle QuantityFeatures.
from train_tfidf_baseline import extract_bedrooms  # noqa: E402,F401

MAX_BEDROOM_CLASS = 5
NOT_RELATED_ID = 6


def project_path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_DIR / path).resolve()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("texts", nargs="*", help="one or more prompts to classify")
    parser.add_argument("--model-dir", default="models/tfidf_logreg_out_t")
    parser.add_argument("--input-file", default=None,
                        help="UTF-8 text file with one prompt per line")
    parser.add_argument("--min-confidence", type=float, default=0.5,
                        help="flag predictions whose top probability is below this value")
    parser.add_argument("--hybrid", action="store_true",
                        help="let the rule parser's count override bedroom-class predictions")
    return parser.parse_args()


def main():
    args = parse_args()
    prompts = list(args.texts)
    if args.input_file:
        input_path = project_path(args.input_file)
        prompts.extend(line.strip() for line in input_path.read_text(encoding="utf-8").splitlines()
                       if line.strip())
    if not prompts:
        raise ValueError("Provide prompt text or use --input-file")

    model_dir = project_path(args.model_dir)
    model_path = model_dir / "model.joblib"
    metadata_path = model_dir / "metadata.json"
    if not model_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"Model artifacts not found in {model_dir}; train the model first")
    # Only load a joblib model that you created and trust; joblib uses pickle internally.
    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    label_names = {int(key): value for key, value in metadata["label_names"].items()}

    probabilities = model.predict_proba(prompts)
    classes = [int(c) for c in model.classes_]
    for text, scores in zip(prompts, probabilities):
        ranked = sorted(zip(classes, scores), key=lambda item: item[1], reverse=True)
        model_label, confidence = ranked[0]
        parsed_total, mentions, _ = extract_bedrooms(text)
        parsed_class = min(parsed_total, MAX_BEDROOM_CLASS)

        label, override = model_label, False
        if args.hybrid and model_label != NOT_RELATED_ID and mentions > 0:
            label = parsed_class
            override = label != model_label

        result = {
            "text": text,
            "label": label,
            "label_name": label_names[label],
            "model_label": model_label,
            "rule_override": override,
            "confidence": float(confidence),
            "low_confidence": bool(confidence < args.min_confidence),
            "parsed_bedrooms": parsed_total,
            # True when the model picks a bedroom class that differs from the parser's count.
            "parser_disagrees": bool(model_label != NOT_RELATED_ID and mentions > 0
                                     and model_label != parsed_class),
            "top_3": [{"label": i, "label_name": label_names[i], "probability": float(p)}
                      for i, p in ranked[:3]],
        }
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()