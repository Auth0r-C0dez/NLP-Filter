"""Export a trained model into a self-contained, portable folder.

Read-only with respect to the codebase: it never modifies the project files, the
model folder or the datasets. Everything is written under exports/.

Each run creates   exports/<name>_<UTC timestamp>/   (kept as history)
and refreshes      exports/<name>_latest/            (always the newest export)

The export folder contains the trained model, the exact code copies needed to load it,
a ready-to-use predictor.py, a manifest with file hashes and library versions, and a
self-test that is run automatically to prove the export works on its own.
"""
import argparse
import ast
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True  # do not create __pycache__ folders in the project

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

MARKER = ".flanora_export"  # only folders carrying this file may ever be replaced
ENTRY_MODULES = ["train_tfidf_baseline"]  # code the pickled model depends on

SELF_TEST_PROMPTS = [
    "Design a home with two bedrooms and a kitchen.",
    "4 bedroom layout with 2 master bedrooms, 2 guest rooms, and kitchen",
    "3 bedroom layout with master bedroom, parents bedroom, guest room, and kitchen",
    "How much does a 2 bedroom flat rent for in Pune right now?",
    "Best mattress for a small bedroom?",
    "floor plan for a small office with a reception and two cabins",
    "Generate floor plan for my new house. Requirements: one master bedroom; two bathrooms; one garage",
    "Write me a poem about the monsoon",
]

PREDICTOR_SOURCE = r'''"""Standalone predictor for the exported Flanora classifier.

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
'''


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_dependencies(entry_modules):
    """Project .py files imported (recursively) by the entry modules."""
    seen, queue = set(), list(entry_modules)
    while queue:
        name = queue.pop()
        if name in seen:
            continue
        path = PROJECT_DIR / f"{name}.py"
        if not path.is_file():
            continue
        seen.add(name)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                queue.extend(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                queue.append(node.module.split(".")[0])
    return sorted(seen)


def resolve(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_DIR / path).resolve()


def replace_generated_dir(target):
    """Remove a folder only if this script created it (it carries the marker file)."""
    if target.exists():
        if not (target / MARKER).is_file():
            raise RuntimeError(f"Refusing to overwrite {target}: it was not created by this "
                               f"export script (missing {MARKER}).")
        shutil.rmtree(target)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", default="models/tfidf_qty_out_t",
                        help="folder produced by train_tfidf_baseline.py")
    parser.add_argument("--out-dir", default="exports", help="where exports are written")
    parser.add_argument("--name", default="flanora_classifier", help="export name prefix")
    parser.add_argument("--no-verify", action="store_true",
                        help="skip the automatic self-test of the exported folder")
    return parser.parse_args()


def main():
    args = parse_args()
    model_dir = resolve(args.model_dir)
    out_root = resolve(args.out_dir)
    if out_root == PROJECT_DIR or model_dir in out_root.parents or out_root == model_dir:
        raise ValueError("--out-dir must be a separate folder (e.g. exports), not the project "
                         "root or inside the model folder")
    model_file, metadata_file = model_dir / "model.joblib", model_dir / "metadata.json"
    for path in (model_file, metadata_file):
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found - train the model first")

    # Compute expected answers with the SOURCE model (read-only use of project code).
    import joblib
    import sklearn
    from train_tfidf_baseline import hybrid_label
    model = joblib.load(model_file)
    probabilities = model.predict_proba(SELF_TEST_PROMPTS)
    classes = [int(c) for c in model.classes_]
    self_test = [{"text": text,
                  "expected_label": int(hybrid_label(classes[int(scores.argmax())], text))}
                 for text, scores in zip(SELF_TEST_PROMPTS, probabilities)]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    export_dir = out_root / f"{args.name}_{stamp}"
    latest_dir = out_root / f"{args.name}_latest"
    if export_dir.exists():
        raise FileExistsError(f"{export_dir} already exists; wait a second and retry")
    export_dir.mkdir(parents=True)

    try:
        shutil.copy2(model_file, export_dir / "model.joblib")
        shutil.copy2(metadata_file, export_dir / "metadata.json")
        metrics_file = model_dir / "metrics.json"
        if metrics_file.is_file():
            shutil.copy2(metrics_file, export_dir / "metrics.json")

        modules = local_dependencies(ENTRY_MODULES)
        for name in modules:
            shutil.copy2(PROJECT_DIR / f"{name}.py", export_dir / f"{name}.py")
        (export_dir / "predictor.py").write_text(PREDICTOR_SOURCE, encoding="utf-8")
        (export_dir / "self_test.json").write_text(json.dumps(self_test, indent=2),
                                                   encoding="utf-8")
        (export_dir / "requirements.txt").write_text(
            f"scikit-learn=={sklearn.__version__}\njoblib=={joblib.__version__}\n"
            f"numpy=={__import__('numpy').__version__}\nscipy=={__import__('scipy').__version__}\n",
            encoding="utf-8")

        files = sorted(p.name for p in export_dir.iterdir() if p.is_file())
        manifest = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_model_dir": str(model_dir),
            "source_model_sha256": sha256(model_file),
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "bundled_code_modules": modules,
            "files": {name: sha256(export_dir / name) for name in files},
            "note": "Load with the same scikit-learn version listed here.",
        }
        (export_dir / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                                  encoding="utf-8")
        (export_dir / MARKER).write_text("generated by export_model.py\n", encoding="utf-8")

        if not args.no_verify:
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            result = subprocess.run([sys.executable, "predictor.py", "--self-test"],
                                    cwd=export_dir, env=env, capture_output=True, text=True)
            print(result.stdout.strip() or result.stderr.strip())
            if result.returncode != 0:
                raise RuntimeError("Exported folder failed its self-test:\n" + result.stderr)
    except Exception:
        shutil.rmtree(export_dir, ignore_errors=True)  # only the folder created this run
        raise

    replace_generated_dir(latest_dir)
    shutil.copytree(export_dir, latest_dir)

    print(f"Exported to : {export_dir}")
    print(f"Latest copy : {latest_dir}")
    print(f"Bundled code: {', '.join(m + '.py' for m in modules)}")


if __name__ == "__main__":
    main()