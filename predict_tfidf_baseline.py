"""Predict bedroom-count classes with a saved TF-IDF + quantity-feature baseline."""
import argparse
import json
import sys
from pathlib import Path

import joblib

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

# Importing this module is required so joblib can unpickle QuantityFeatures.
from train_tfidf_baseline import extract_bedrooms, hybrid_label  # noqa: E402,F401

MAX_BEDROOM_CLASS = 5
NOT_RELATED_ID = 6


def project_path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_DIR / path).resolve()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("texts", nargs="*", help="one or more prompts to classify")
    parser.add_argument("--model-dir", default="models/tfidf_qty_jdataset_all")
    parser.add_argument("--input-file", default=None,
                        help="UTF-8 text file with one prompt per line")
    parser.add_argument("--input-format", choices=("auto", "text", "jsonl"), default="auto",
                        help="input-file format; auto detects .jsonl files")
    parser.add_argument("--output-file", default=None,
                        help="optional path for JSONL prediction output")
    parser.add_argument("--min-confidence", type=float, default=0.5,
                        help="flag predictions whose top probability is below this value")
    parser.add_argument("--hybrid", action="store_true",
                        help="apply rule safety net (parser count wins; commerce text -> class 6)")
    return parser.parse_args()


def main():
    args = parse_args()
    prompts = list(args.texts)
    expected_labels = [None] * len(prompts)
    input_path = None
    if args.input_file:
        input_path = project_path(args.input_file)
        input_format = args.input_format
        if input_format == "auto":
            input_format = "jsonl" if input_path.suffix.lower() == ".jsonl" else "text"
        lines = input_path.read_text(encoding="utf-8").splitlines()
        if input_format == "text":
            file_rows = [(line.strip(), None) for line in lines if line.strip()]
        else:
            file_rows = []
            for line_number, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{input_path}:{line_number}: invalid JSON: {exc}") from exc
                text = row.get("text") if isinstance(row, dict) else None
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"{input_path}:{line_number}: text must be a non-empty string")
                label = row.get("label")
                if label is not None and (isinstance(label, bool) or not isinstance(label, int)
                                          or label not in range(7)):
                    raise ValueError(f"{input_path}:{line_number}: label must be an integer from 0 to 6")
                file_rows.append((text, label))
        prompts.extend(text for text, _ in file_rows)
        expected_labels.extend(label for _, label in file_rows)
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
    output_rows = []
    for text, scores, expected in zip(prompts, probabilities, expected_labels):
        ranked = sorted(zip(classes, scores), key=lambda item: item[1], reverse=True)
        model_label, confidence = ranked[0]
        parsed_total, mentions, _ = extract_bedrooms(text)
        parsed_class = min(parsed_total, MAX_BEDROOM_CLASS)

        label = hybrid_label(model_label, text) if args.hybrid else model_label
        result = {
            "text": text,
            "label": label,
            "label_name": label_names[label],
            "model_label": model_label,
            "rule_override": label != model_label,
            "confidence": float(confidence),
            "low_confidence": bool(confidence < args.min_confidence),
            "parsed_bedrooms": parsed_total,
            "parser_disagrees": bool(model_label != NOT_RELATED_ID and mentions > 0
                                      and model_label != parsed_class),
            "top_3": [{"label": i, "label_name": label_names[i], "probability": float(p)}
                      for i, p in ranked[:3]],
        }
        if expected is not None:
            result["actual_label"] = expected
            result["correct"] = bool(label == expected)
        output_rows.append(json.dumps(result, ensure_ascii=False))

    if args.output_file:
        output_path = project_path(args.output_file)
        if input_path is not None and output_path == input_path.resolve():
            raise ValueError("--output-file must not overwrite --input-file")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(chr(10).join(output_rows) + chr(10), encoding="utf-8")
    else:
        for row in output_rows:
            print(row)

if __name__ == "__main__":
    main()