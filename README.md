# Data creation pipeline

This is the standalone data-generation code copied from Trial. It creates labeled text examples for the seven bedroom-count classes. Local outputs are written under this folder when relative paths are used.

From `F:\Floor\Trial` run:

```powershell
python data_creation_pipeline/test_pipeline.py
python data_creation_pipeline/build_dataset.py --no-llm --n-total 5000 --out-dir out_t
python data_creation_pipeline/build_dataset.py --mock-llm --n-total 3000 --out-dir out_m
```

Generated datasets and caches are ignored by Git. The pipeline can generate template-only data without network/API credentials, or exercise the language-model branches using the mock provider. Real LLM providers require API credentials and configured models. See `PROJECT_DOCUMENTATION.md` for detailed logic and data format.
