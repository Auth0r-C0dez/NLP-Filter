"""Standalone predictor for the exported Flanora classifier.

Usage (from any folder):
    python predictor.py "Design a 3BHK house with a pooja room"
    python predictor.py --input-file prompts.txt
    python predictor.py --self-test

Use from Python:
    from predictor import FlanoraClassifier
    clf = FlanoraClassifier()
    print(clf.predict("Design a home with two bedrooms and a kitchen.")["label"])
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import joblib  # noqa: E402

# Importing this module is required: the pickled model references its classes.
from train_tfidf_baseline import extract_bedrooms, hybrid_label  # noqa: E402

MAX_BEDROOM_CLASS = 5
NOT_RELATED_ID = 6


class FlanoraClassifier:
    def __init__(self, model_dir=None, hybrid=True, min_confidence=0.5):
        self.dir = Path(model_dir) if model_dir else HERE
        # Only load model files you created and trust; joblib uses pickle internally.
        self.model = joblib.load(self.dir / "model.joblib")
        metadata = json.loads((self.dir / "metadata.json").read_text(encoding="utf-8"))
        self.label_names = {int(k): v for k, v in metadata["label_names"].items()}
        self.classes = [int(c) for c in self.model.classes_]
        self.hybrid = hybrid
        self.min_confidence = min_confidence

    def predict_many(self, texts):
        probabilities = self.model.predict_proba(list(texts))
        results = []
        for text, scores in zip(texts, probabilities):
            ranked = sorted(zip(self.classes, scores), key=lambda item: item[1], reverse=True)
            model_label, confidence = ranked[0]
            parsed_total, mentions, _ = extract_bedrooms(text)
            label = hybrid_label(model_label, text) if self.hybrid else model_label
            results.append({
                "text": text,
                "label": int(label),
                "label_name": self.label_names[int(label)],
                "model_label": int(model_label),
                "rule_override": bool(label != model_label),
                "confidence": float(confidence),
                "low_confidence": bool(confidence < self.min_confidence),
                "parsed_bedrooms": int(parsed_total),
                "parser_disagrees": bool(
                    model_label != NOT_RELATED_ID and mentions > 0
                    and model_label != min(parsed_total, MAX_BEDROOM_CLASS)),
                "top_3": [{"label": int(i), "label_name": self.label_names[int(i)],
                           "probability": float(p)} for i, p in ranked[:3]],
            })
        return results

    def predict(self, text):
        return self.predict_many([text])[0]


def self_test():
    clf = FlanoraClassifier(hybrid=True)
    cases = json.loads((HERE / "self_test.json").read_text(encoding="utf-8"))
    failures = []
    for case in cases:
        got = clf.predict(case["text"])["label"]
        if got != case["expected_label"]:
            failures.append((case["text"], case["expected_label"], got))
    if failures:
        for text, expected, got in failures:
            print(f"FAIL expected={expected} got={got} | {text}")
        sys.exit(1)
    print(f"self-test passed ({len(cases)} prompts match the source model)")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("texts", nargs="*")
    parser.add_argument("--input-file", default=None)
    parser.add_argument("--no-hybrid", action="store_true")
    parser.add_argument("--min-confidence", type=float, default=0.5)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    prompts = list(args.texts)
    if args.input_file:
        lines = Path(args.input_file).read_text(encoding="utf-8").splitlines()
        prompts.extend(line.strip() for line in lines if line.strip())
    if not prompts:
        parser.error("provide prompt text, --input-file, or --self-test")
    clf = FlanoraClassifier(hybrid=not args.no_hybrid, min_confidence=args.min_confidence)
    for result in clf.predict_many(prompts):
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
