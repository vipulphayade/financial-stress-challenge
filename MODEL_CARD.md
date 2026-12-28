# Model Card: Structural Financial Stress Probit

## Model summary
A seven-factor structural Gaussian Probit model for predicting `liquidity_stress_next_30d`. The final selected variant uses Bayesian ridge shrinkage toward a fixed structural weight prior; an archived alternative uses fixed-quota Gaussian threshold integration.

## Intended use
- Educational and research demonstration of reproducible tabular risk modeling.
- Reproducing the recorded competition result and validation pipeline.
- Not for credit decisions, customer eligibility, or any production financial decision without independent validation and governance.

## Inputs
- Six monthly financial history windows per row from the competition dataset.
- Customer profile fields and activity indicators.
- Seven engineered structural factors: balance deterioration, income deterioration, withdrawal ratio, bill-payment ratio, outflow/inflow ratio, balance volatility, and inactivity.
- Raw competition data is not redistributed; users must obtain it under the competition rules.

## Outputs
A probability in `[0,1]` for stress within the next 30 days. Submission files contain `ID` and `Target`.

## Training and validation
- Train rows: 40,000; Test rows: 30,000.
- Validation: two stratified five-fold partitions (seeds 42 and 2026) with fold-level checks, calibration/ECE, paired bootstrap, and correlation diagnostics.
- No Test labels used.

## Performance
| Candidate | Public score | Private score | CV1 LL | CV2 LL |
|---|---:|---:|---:|---:|
| C03 selected | 0.744516779 | 0.735700239 | 0.226709 | 0.226811 |
| C02 best private archived | 0.744515173 | 0.735739456 | 0.226701 | 0.226701 |

Final competition rank for the selected entry: 50 (82 submissions made).

## Limitations and ethics
- Data is a historical competition dataset; relationships may not generalize.
- Predictions are associational, not causal.
- Public/private leaderboard differences show that tiny score gaps are noise-level.
- No protected attributes are intentionally used in the structural factors.
- Raw data and customer-level rows are not included in this repository.
- Scores are owner-recorded from the leaderboard; no independent platform login verification is included.

## Reproducibility
See `README.md`, `TECHNICAL_REPORT.md`, `src/structural.py`, and `SHA256SUMS.txt`. Local verification (`scripts/verify_showcase.py`, `tests/test_structural.py`) checks file hashes, submission structure, and core model invariants.

This is a curated methods-and-results showcase rather than a complete replication package: raw data and every original fitting/calibration script for `C02` and `C03` are not included. Exact leaderboard scores are recorded outcomes and should not be expected to reproduce bit-for-bit across environments; the structural formulation, validation design, and recorded results are presented for scientific transparency.
