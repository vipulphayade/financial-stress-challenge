# Technical Report

## 1. Problem and metric

The task predicts a binary financial-stress outcome (`liquidity_stress_next_30d`) with a 15% base rate.

The project objective was to produce calibrated probabilities; the score combines ranking and log-loss quality:

\[
\text{Score} \approx 0.6 + 0.4 \times \text{AUC} - 1.0084 \times \text{LogLoss}
\]

Log-loss calibration is therefore more sensitive than small AUC changes.

## 2. Data structure audit

Independent checks established:

- Train: 10,000 contiguous blocks × 4 snapshots = 40,000 rows.
- Test: 10,000 blocks × 3 snapshots = 30,000 rows.
- Static profile columns are constant within each inferred block.
- Each of the four Train snapshots contains exactly 1,500 positives.
- Train and Test profile groups align across all 10,000 blocks.
- Row IDs are unique per row; they are not customer keys.

The model uses no Test labels. Test features are used only for documented feature scaling/standardization and quota calibration.

## 3. Seven structural risk factors

The structural representation summarizes financial deterioration:

1. Balance deterioration — recent vs older average balance.
2. Income deterioration — recent vs older inflows.
3. Withdrawal ratio — recent vs older withdrawal activity.
4. Bill-payment ratio — recent vs older bill/merchant activity.
5. Outflow/inflow ratio — recent outflow relative to inflow.
6. Balance volatility — instability of monthly balance.
7. Inactivity — `1 - activity_rate_90d`.

Factors are capped at the 99th percentile and standardized within snapshots.

## 4. Gaussian Probit structural model

Let \(Z_{it}\) be the seven standardized factors for row \(i\) in snapshot \(t\).

\[
S_{it} = Z_{it} \cdot w, \qquad
P(Y_{it}=1) = \Phi(S_{it} + c_t)
\]

- \(w\) is the fixed structural weight vector scaled by 20: `[5, 3, 3, 2, 4, 2, 1] / 20`.
- Snapshot constants \(c_t\) are calibrated so each snapshot averages to the known 15% base rate.
- Noise scale is fixed at `0.35`.

## 5. Final selected candidates

### C03 — Bayesian-shrinkage structural Probit
- Structural prior weights are shrunk with a ridge penalty.
- Group-specific shrinkage was used, with snapshot intercepts calibrated to 15%.
- CV1 LL `0.226709`, AUC `0.922684`.
- CV2 LL `0.226811`, AUC `0.922629`.
- Public `0.744516779`, private `0.735700239`.
- Final leaderboard rank **50**.

### C02 — Fixed-quota Gaussian Probit
- Models the known 15% positive quota through threshold-integrated conditional probabilities.
- Higher Monte Carlo simulation counts converged to the closed-form Gaussian Probit calibration.
- CV1/CV2 LL `0.226701`, AUC `0.922705`.
- Public `0.744515173`, private `0.735739456`.
- Best archived private score; would have placed approximately rank **32**.

## 6. Validation design

- CV1: stratified five-fold, seed 42.
- CV2: stratified five-fold, seed 2026.
- Repeated partitions are not independent external holdouts.
- Reported metrics: pooled Log Loss, ROC AUC, Brier score, ECE, fold stability, paired bootstrap, prediction/residual correlation.
- Prediction correlation between C02 and C03 on CV1: `0.99945`.

## 7. Exploratory techniques and negative findings

The following were tested and rejected because they degraded validation:

- customer-panel feature augmentation;
- empirical-Bayes customer random effects;
- nonlinear spline/interaction corrections;
- groupwise ranking objectives;
- high-dimensional feature-matrix models;
- nested ensemble blending with non-structural models.

These findings support keeping the final solution parsimonious and probability-calibrated.

## 8. Integrity and reproducibility scope

- No Test labels used.
- Submission CSVs contain 30,000 rows, exact sample ID order, unique IDs, and finite probabilities in `[0,1]`.
- Hashes are listed in `SHA256SUMS.txt`.
- Raw competition data is not redistributed.
- This repository is a methods-and-results exhibit, not a bit-for-bit replication package: it includes the structural formulation, validation design, folds, curated submissions, and core utilities, but not the raw data or every original fitting/calibration script. Reruns may differ due to dependency versions, numerical solvers, and simulation settings. The scientific claim rests on transparent theory, validation protocol, and recorded outcomes rather than exact regeneration of the competition scores.
