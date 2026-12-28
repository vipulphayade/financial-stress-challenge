# Dataset Notes

Raw competition data is intentionally excluded from this repository.

To run the structural utilities, place the three competition files under `showcase/dataset/`:

```text
dataset/
  Train.csv
  Test.csv
  SampleSubmission.csv
```

Expected SHA-256 hashes are embedded in `src/structural.py`; the loader verifies file hashes before use.

The included `data_dictionary.csv` documents the raw schema. Validation fold files are provided under `artifacts/validation/` for reproducibility. Do not use Test labels; none are required by the pipeline.
