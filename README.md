# Financial Stress Challenge

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A clean, scientifically grounded structural Gaussian Probit showcase for the November Edition financial-stress prediction task.

**Start here:** [Technical report](TECHNICAL_REPORT.md) · [Model card](MODEL_CARD.md) · [Final result JSON](results/final_result.json) · [Verify locally](scripts/verify_showcase.py)

## Result at a glance

| Item | Value |
|---|---:|
| Zindi submissions made | **82** |
| Final selected candidate | **C03** (`VGCFygG7`) |
| Final public score | **0.744516779** |
| Final private score | **0.735700239** |
| Final leaderboard rank | **50** |
| Best archived private-score candidate | **C02** (`ZGSorB8s`) |
| C02 public score | **0.744515173** |
| C02 private score | **0.735739456** |
| C02 approximate final private rank if selected | **~32** |

## The interesting lesson: public vs private

`C03` was the public leaderboard choice, while `C02` had the stronger archived private score by `0.000039217`. The public difference between them was only `0.000001606` — far below meaningful noise. The final outcome is a useful example of why very small public leaderboard gaps should not drive selection.

This repository presents both:

- the **selected** candidate `C03`;
- the **best-private candidate** `C02`.

The pair is highly correlated, so it should be understood as a public/private selection lesson, not a diversification claim.

## Approach

1. **Panel structure audit**
   - Verified 10,000 Train blocks × 4 observations and 10,000 Test blocks × 3 observations.
   - Confirmed static-profile alignment across blocks and exact 1,500 positives per Train snapshot.
   - Confirmed IDs are unique per row, not customer identifiers.
2. **Seven structural factors**
   - Balance deterioration, income deterioration, withdrawal ratio, bill-payment ratio, outflow/inflow ratio, balance volatility, and inactivity.
3. **Gaussian Probit model**
   - Fixed structural weights, capped/standardized snapshot features, and snapshot-level 15% intercept calibration.
4. **Fixed-quota Gaussian Probit**
   - Models the known 15% stress base rate using threshold-integrated conditional selection probabilities.
5. **Bayesian ridge shrinkage**
   - Regularizes structural coefficients toward the prior to reduce estimation variance.
6. **Validation**
   - CV1 and CV2 stratified five-fold partitions; fold stability; calibration/ECE; paired bootstrap; prediction/residual correlation.
   - No Test labels were used.
7. **Diagnostics**
   - Customer-panel, hierarchical/random-effect, nonlinear, ranking, and large feature-matrix experiments were evaluated but not selected because they degraded validation.

## Selected model results

| Candidate | Role | CV1 LL | CV1 AUC | CV2 LL | CV2 AUC | Public | Private |
|---|---|---:|---:|---:|---:|---:|---:|
| C03 | Final selected | 0.226709 | 0.922684 | 0.226811 | 0.922629 | 0.744516779 | 0.735700239 |
| C02 | Best private archived | 0.226701 | 0.922705 | 0.226701 | 0.922705 | 0.744515173 | 0.735739456 |

![Public and private scores](results/figures/public_private_comparison.png)

![CV1 and CV2 log loss](results/figures/cv_logloss_comparison.png)

![CV1 calibration](results/figures/calibration_cv1.png)

## Repository structure

```text
financial-stress-challenge/
  README.md
  TECHNICAL_REPORT.md
  MODEL_CARD.md
  LICENSE
  requirements.txt
  SHA256SUMS.txt
  src/
    __init__.py
    structural.py                 # inspectable core model and factor logic
  scripts/
    verify_showcase.py            # manifest, schema, and metadata checks
  tests/
    test_structural.py            # unit tests for core invariants
  submissions/
    C03_BAYES_SHRINKAGE_PROBIT.csv
    C02_FIXED_QUOTA_GAUSSIAN_PROBIT.csv
  results/
    selected_candidates.csv
    validation_summary.csv
    submission_history_82.csv
    final_result.json
    figures/
  dataset/
    README.md
    data_dictionary.csv
  artifacts/
    validation/
      CV_VERSION_1_STRATIFIED_5FOLD_SEED42_folds.csv
      CV_VERSION_1_STRATIFIED_5FOLD_SEED42_metadata.json
      CV_VERSION_2_STRATIFIED_5FOLD_SEED2026_folds.csv
      CV_VERSION_2_STRATIFIED_5FOLD_SEED2026_metadata.json
```

## Data policy

Raw `Train.csv`, `Test.csv`, and `SampleSubmission.csv` are **not redistributed** in this showcase. Users must obtain the data through the competition rules. Place the files in the repository's `dataset/` directory to run the structural utilities:

```text
dataset/
  Train.csv
  Test.csv
  SampleSubmission.csv
```

Expected SHA-256 hashes are embedded in `src/structural.py`. Validation folds are included in `artifacts/validation/`.

## Quickstart

```bash
git clone https://github.com/vipulphayade/financial-stress-challenge.git
cd financial-stress-challenge
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Example structural baseline:

```python
from src.structural import load_inputs, predict_m69

inputs = load_inputs()       # expects dataset/ under the repository root
result = predict_m69(inputs)
print(result["metrics"])
```

The selected submission file is:

```text
submissions/C03_BAYES_SHRINKAGE_PROBIT.csv
```

The best-private comparison file is:

```text
submissions/C02_FIXED_QUOTA_GAUSSIAN_PROBIT.csv
```

## Quality checks

The repository is self-checking without requiring the raw competition data:

```bash
python scripts/verify_showcase.py
python -m unittest discover -s tests -v
```

`scripts/verify_showcase.py` verifies every file against `SHA256SUMS.txt`, checks both submission files for the expected 30,000-row `ID,Target` schema, probability bounds, and uniqueness, and validates the recorded final-record metadata.

## Reproducibility scope and disclaimer

This repository is a curated scientific showcase, not a turn-key replication package for the original competition runs. It documents the modeling rationale, feature definitions, validation protocol and folds, curated submissions, checksums, and an inspectable core implementation in `src/structural.py`. It does not include the raw competition data or every experimental script used to fit and calibrate the original `C02` and `C03` entries.

The contribution is transparency of the accepted structural Gaussian Probit methodology, Bayesian shrinkage rationale, validation process, and recorded outcomes. Exact leaderboard scores should not be expected to reproduce bit-for-bit; reruns can differ with dependency versions, numerical solvers, and calibration or simulation settings. The reported scores are recorded outputs from the original pipeline, included for scientific provenance rather than as a claim of exact computational replication.

## Transparency practices

- Frozen input, fold, and submission SHA-256 manifests.
- Deterministic seeds, fixed fold assignments, and explicit no-Test-label policy.
- Careful separation between exploratory experiments and the two curated submission files.
- Transparent public/private result reporting, including the archived better-private candidate.
- Automated schema/integrity checks and unit tests.
- Documented data policy: raw customer rows are never redistributed.
- Model card covering intended use, limits, ethics, and performance.

## Validation notes

- `C02` and `C03` prediction correlation on CV1 is `0.99945`.
- `C02` has a small positive mean CV1 bootstrap proxy difference over `C03`, but the interval includes zero: the two are effectively tied in validation.
- Public differences between them are noise-level.
- All 82 submissions are summarized in `results/submission_history_82.csv`; the final result is in `results/final_result.json`.

## Scope and limitations

- The showcase includes only the selected candidate and the best-private comparison candidate; exploratory models are intentionally omitted.
- Exact end-to-end fitting and calibration scripts for `C02` and `C03` are not included; see the reproducibility disclaimer above.
- Scores are owner-recorded from the Zindi leaderboard; no independent login verification is included.
- The task has a small public/private split effect; conclusions about tiny score differences should remain cautious.
- No Test labels were used in model fitting or selection features.
- Raw data is excluded from redistribution.
