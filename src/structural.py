"""Core structural seven-factor Gaussian Probit model.

This module provides the clean, reproducible implementation used in the showcase.
It does not use Test labels. Fixed weights, noise scale, snapshot calibration,
feature capping/standardization, rank-independent scoring helpers, and validation
utilities are included for the final selected structural model and the
fixed-quota / Bayesian-shrinkage variants.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.stats import norm
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
ID_COL = "ID"
TARGET_COL = "liquidity_stress_next_30d"
TRAIN_SHA256 = "d7b5f10e7f7855644337ad2a8f460f8581596ffc787b0a1e11944bf7ed46f185"
TEST_SHA256 = "d77a87cd19d06e364cad49404fdd1f60172d35812e6572ffbaf774e8fc0200a6"
SAMPLE_SHA256 = "abe8491a7a01fb2567632589ed2633db62352d4711de29a911fff0c26db45535"
CV1_SHA256 = "029196f9d5536bd7dbf5189fe02ea87159a23f9da7ccdd6fba8d671f255fbad7"
CV1_NAME = "CV_VERSION_1_1_STRATIFIED_5FOLD_SEED42"  # replaced below
CV1_NAME = "CV_VERSION_1_STRATIFIED_5FOLD_SEED42"
CV2_NAME = "CV_VERSION_2_STRATIFIED_5FOLD_SEED2026"
BASE_RATE = 0.15
CAP_QUANTILE = 0.99
NOISE_SD = 0.35
WEIGHTS_INT = np.array([5, 3, 3, 2, 4, 2, 1], dtype=float)
WEIGHTS = WEIGHTS_INT / 20.0
W_FIXED = WEIGHTS / NOISE_SD
FACTOR_NAMES = [
    "balance_drop",
    "income_drop",
    "withdraw_ratio",
    "bill_ratio",
    "outflow_inflow_ratio",
    "balance_volatility",
    "inactivity",
]
INFLOW = ["received", "deposit", "transfer_from_bank"]
OUTFLOW = ["withdraw", "paybill", "merchantpay", "mm_send"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Inputs:
    train: pd.DataFrame
    test: pd.DataFrame
    sample: pd.DataFrame
    y: np.ndarray
    hashes: dict[str, str]


def load_inputs(root: Path = ROOT, verify_hashes: bool = True) -> Inputs:
    data = root / "dataset"
    paths = {
        "train": data / "Train.csv",
        "test": data / "Test.csv",
        "sample": data / "SampleSubmission.csv",
    }
    hashes = {k: sha256_file(p) for k, p in paths.items()}
    if verify_hashes:
        expected = {"train": TRAIN_SHA256, "test": TEST_SHA256, "sample": SAMPLE_SHA256}
        for k, h in expected.items():
            if hashes[k] != h:
                raise ValueError(f"{k} hash mismatch: {hashes[k]} != {h}")
    train = pd.read_csv(paths["train"], dtype={ID_COL: "string"})
    test = pd.read_csv(paths["test"], dtype={ID_COL: "string"})
    sample = pd.read_csv(paths["sample"], dtype={ID_COL: "string"})
    if len(train) != 40000 or len(test) != 30000:
        raise ValueError(f"Unexpected row counts: {len(train)}, {len(test)}")
    if not (test[ID_COL].astype(str).to_numpy() == sample[ID_COL].astype(str).to_numpy()).all():
        raise ValueError("Test ID order does not match SampleSubmission")
    y = train[TARGET_COL].to_numpy(dtype=int)
    if not set(np.unique(y)).issubset({0, 1}) or abs(y.mean() - BASE_RATE) > 1e-12:
        raise ValueError(f"Unexpected target: mean={y.mean()}")
    return Inputs(train=train, test=test, sample=sample, y=y, hashes=hashes)


def load_folds(root: Path, name: str) -> np.ndarray:
    path = root / "artifacts" / "validation" / f"{name}_folds.csv"
    df = pd.read_csv(path)
    if list(df.columns) != ["row_position", "validation_fold"]:
        raise ValueError(f"Unexpected fold schema in {path}")
    if len(df) != 40000 or not np.array_equal(df["row_position"].to_numpy(), np.arange(40000)):
        raise ValueError(f"Unexpected fold rows in {path}")
    if name == CV1_NAME and sha256_file(path) != CV1_SHA256:
        raise ValueError("CV1 fold hash mismatch")
    return df["validation_fold"].to_numpy(dtype=int)


def _monthly(df: pd.DataFrame, col: str) -> np.ndarray:
    return np.stack([df[f"m{m}_{col}"].to_numpy(dtype=float) for m in range(1, 7)], axis=1)


def _total(df: pd.DataFrame, types: Iterable[str]) -> np.ndarray:
    return sum(_monthly(df, f"{t}_total_value") for t in types)


def build_factors(df: pd.DataFrame, sums: bool = True) -> np.ndarray:
    """Return the seven structural risk factors for every row."""
    recent_mean = lambda a: a[:, :3].mean(axis=1)
    older_mean = lambda a: a[:, 3:].mean(axis=1)
    drop = lambda a: np.maximum(1.0 - (recent_mean(a) + 1.0) / (older_mean(a) + 1.0), 0.0)
    ratio = lambda a, b: (a + 1.0) / (b + 1.0)

    balance = _monthly(df, "daily_avg_bal")
    income = _total(df, INFLOW)
    outflow = _total(df, OUTFLOW)
    withdraw = _monthly(df, "withdraw_total_value")
    bills = _total(df, ["paybill", "merchantpay"])
    if sums:
        flow_ratio = ratio(outflow[:, :3].sum(axis=1), income[:, :3].sum(axis=1))
    else:
        flow_ratio = ratio(recent_mean(outflow), recent_mean(income))
    return np.stack(
        [
            drop(balance),
            drop(income),
            ratio(recent_mean(withdraw), older_mean(withdraw)),
            ratio(recent_mean(bills), older_mean(bills)),
            flow_ratio,
            balance.std(axis=1),
            1.0 - df["x_90_d_activity_rate"].to_numpy(dtype=float),
        ],
        axis=1,
    )


def train_snapshots(n: int = 40000) -> np.ndarray:
    return np.arange(n) % 4


def test_snapshots(n: int = 30000) -> np.ndarray:
    return np.arange(n) % 3 + 4


def at15(index: np.ndarray, lim: float = 5.0) -> float:
    """Intercept c such that mean Phi(index + c) equals the known 15% base rate."""
    if lim <= 0:
        raise ValueError("lim must be positive")
    return float(brentq(lambda c: norm.cdf(index + c).mean() - BASE_RATE, -lim, lim))


def fit_fixed_intercept(index: np.ndarray, y: np.ndarray) -> float:
    nll = lambda c: -np.sum(y * norm.logcdf(index + c[0]) + (1 - y) * norm.logcdf(-(index + c[0])))
    return float(minimize(nll, x0=np.array([-1.5]), method="L-BFGS-B").x[0])


def fit_free_probit(Z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, bool, int]:
    """Fit slope vector and intercept by MLE. Returns (slopes, intercept, success, nit)."""
    k = Z.shape[1]
    init = np.r_[np.zeros(k), -1.5]
    nll = lambda w: -np.sum(y * norm.logcdf(Z @ w[:-1] + w[-1]) + (1 - y) * norm.logcdf(-(Z @ w[:-1] + w[-1])))
    res = minimize(nll, init, method="L-BFGS-B", options={"maxiter": 3000, "ftol": 1e-12, "gtol": 1e-8})
    return res.x[:-1], float(res.x[-1]), bool(res.success), int(res.nit)


def standardize_global(Ftr: np.ndarray, Fte: np.ndarray, concat: bool, cap_train_only: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    cap_source = np.r_[Ftr, Fte] if concat else Ftr
    cap = np.quantile(cap_source, CAP_QUANTILE, axis=0)
    Ftr = np.minimum(Ftr, cap)
    Fte = np.minimum(Fte, cap)
    stat_source = np.r_[Ftr, Fte] if concat else Ftr
    mu = stat_source.mean(axis=0)
    sd = stat_source.std(axis=0)
    Ztr = (Ftr - mu) / sd
    Zte = (Fte - mu) / sd
    return Ztr, Zte, {"cap": cap.tolist(), "mu": mu.tolist(), "sd": sd.tolist(), "cap_source": "train+test" if concat else "train", "z_source": "train+test" if concat else "train"}


def standardize_snapshots(Ftr: np.ndarray, Fte: np.ndarray, snap_tr: np.ndarray, snap_te: np.ndarray, concat: bool) -> tuple[np.ndarray, np.ndarray, dict]:
    cap_source = np.r_[Ftr, Fte] if concat else Ftr
    cap = np.quantile(cap_source, CAP_QUANTILE, axis=0)
    Ftr = np.minimum(Ftr, cap)
    Fte = np.minimum(Fte, cap)
    Ztr = np.empty_like(Ftr)
    Zte = np.empty_like(Fte)
    stats = {}
    for k in np.unique(snap_tr):
        m = snap_tr == k
        source = Ftr
        mu, sd = source[m].mean(axis=0), source[m].std(axis=0)
        Ztr[m] = (Ftr[m] - mu) / sd
        stats[f"train_snap_{int(k)}"] = {"mu": mu.tolist(), "sd": sd.tolist()}
    for k in np.unique(snap_te):
        m = snap_te == k
        if concat:
            source = Fte
            mu, sd = source[m].mean(axis=0), source[m].std(axis=0)
            Zte[m] = (Fte[m] - mu) / sd
            stats[f"test_snap_{int(k)}"] = {"mu": mu.tolist(), "sd": sd.tolist()}
        else:
            mapped = int(k % 4)
            mm = snap_tr == mapped
            mu, sd = Ftr[mm].mean(axis=0), Ftr[mm].std(axis=0)
            Zte[m] = (Fte[m] - mu) / sd
            stats[f"test_snap_{int(k)}_mapped_to_train_snap_{mapped}"] = {"mu": mu.tolist(), "sd": sd.tolist()}
    return Ztr, Zte, {"cap": cap.tolist(), "stats": stats, "cap_source": "train+test" if concat else "train", "z_source": "within_snapshot_train+test" if concat else "within_snapshot_train_only_mapped"}


def ece_10bin(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(p, kind="mergesort")
    chunks = np.array_split(order, 10)
    ece = 0.0
    for idx in chunks:
        if len(idx) == 0:
            continue
        ece += len(idx) / len(y) * abs(y[idx].mean() - p[idx].mean())
    return float(ece)


def binary_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1 - 1e-15)
    ll = float(log_loss(y, p, labels=[0, 1]))
    auc = float(roc_auc_score(y, p))
    return {
        "log_loss": ll,
        "roc_auc": auc,
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece_10bin_quantile": ece_10bin(y, p),
        "mean_pred": float(p.mean()),
        "competition_proxy": float(0.6 + 0.4 * auc - 1.0084 * ll),
    }


def fold_metrics(y: np.ndarray, p: np.ndarray, folds: np.ndarray) -> list[dict]:
    rows = []
    for k in sorted(np.unique(folds)):
        m = folds == k
        met = binary_metrics(y[m], p[m])
        rows.append({"fold": int(k), "n": int(m.sum()), **met})
    return rows


def predict_m69(inputs: Inputs) -> dict:
    """Structural Probit reference: transductive caps/z and 15% intercept per snapshot."""
    Ftr = build_factors(inputs.train, sums=True)
    Fte = build_factors(inputs.test, sums=True)
    snap_tr, snap_te = train_snapshots(len(Ftr)), test_snapshots(len(Fte))
    Ztr, Zte, std_info = standardize_snapshots(Ftr, Fte, snap_tr, snap_te, concat=True)
    index_tr = Ztr @ W_FIXED
    index_te = Zte @ W_FIXED
    p_tr = np.empty(len(Ztr))
    p_te = np.empty(len(Zte))
    intercepts = {}
    for k in np.unique(snap_tr):
        m = snap_tr == k
        c = at15(index_tr[m])
        intercepts[f"train_snap_{int(k)}"] = c
        p_tr[m] = norm.cdf(index_tr[m] + c)
    for k in np.unique(snap_te):
        m = snap_te == k
        c = at15(index_te[m])
        intercepts[f"test_snap_{int(k)}"] = c
        p_te[m] = norm.cdf(index_te[m] + c)
    return {
        "name": "m69_structural_probit_fixed_snapshot15",
        "oof": p_tr,
        "test": p_te,
        "info": {
            "variants": "m69",
            "weights": WEIGHTS.tolist(),
            "noise_sd": NOISE_SD,
            "standardization": std_info,
            "intercepts": intercepts,
            "uses_test_features": True,
            "uses_test_labels": False,
            "uses_labels_for_fit": False,
            "label_prior": BASE_RATE,
        },
    }


def predict_m68(inputs: Inputs, concat: bool = True) -> dict:
    """Global caps/z, one 15% intercept; concat=True is transductive m68, False is train-only."""
    Ftr = build_factors(inputs.train, sums=True)
    Fte = build_factors(inputs.test, sums=True)
    Ztr, Zte, std_info = standardize_global(Ftr, Fte, concat=concat)
    index_tr = Ztr @ W_FIXED
    index_te = Zte @ W_FIXED
    c_tr = at15(index_tr)
    c_te = at15(index_te) if concat else c_tr
    return {
        "name": "m68_structural_probit_fixed_global15" if concat else "m68_trainonly_probit_fixed_global15",
        "oof": norm.cdf(index_tr + c_tr),
        "test": norm.cdf(index_te + c_te),
        "info": {
            "variants": "m68_transductive" if concat else "m68_train_only",
            "weights": WEIGHTS.tolist(),
            "noise_sd": NOISE_SD,
            "standardization": std_info,
            "intercept_train": c_tr,
            "intercept_test": c_te,
            "uses_test_features": bool(concat),
            "uses_test_labels": False,
            "uses_labels_for_fit": False,
            "label_prior": BASE_RATE,
        },
    }


def predict_m69_trainonly(inputs: Inputs) -> dict:
    """Strict inductive wrapper around m69: caps/z/intercepts from Train only."""
    Ftr = build_factors(inputs.train, sums=True)
    Fte = build_factors(inputs.test, sums=True)
    snap_tr, snap_te = train_snapshots(len(Ftr)), test_snapshots(len(Fte))
    Ztr, Zte, std_info = standardize_snapshots(Ftr, Fte, snap_tr, snap_te, concat=False)
    index_tr = Ztr @ W_FIXED
    index_te = Zte @ W_FIXED
    p_tr = np.empty(len(Ztr))
    p_te = np.empty(len(Zte))
    intercepts = {}
    for k in np.unique(snap_tr):
        m = snap_tr == k
        c = at15(index_tr[m])
        intercepts[f"train_snap_{int(k)}"] = c
        p_tr[m] = norm.cdf(index_tr[m] + c)
    for k in np.unique(snap_te):
        m = snap_te == k
        mapped = int(k % 4)
        c = intercepts[f"train_snap_{mapped}"]
        intercepts[f"test_snap_{int(k)}_mapped_to_train_snap_{mapped}"] = c
        p_te[m] = norm.cdf(index_te[m] + c)
    return {
        "name": "m69_trainonly_structural_probit_fixed_snapshot15",
        "oof": p_tr,
        "test": p_te,
        "info": {
            "variants": "m69_train_only",
            "weights": WEIGHTS.tolist(),
            "noise_sd": NOISE_SD,
            "standardization": std_info,
            "intercepts": intercepts,
            "uses_test_features": False,
            "uses_test_labels": False,
            "uses_labels_for_fit": False,
            "label_prior": BASE_RATE,
        },
    }


def predict_m67_cv(inputs: Inputs, folds: np.ndarray) -> dict:
    """m67: train-only global caps/z, fixed weights, fold-scoped MLE intercept."""
    Ftr = build_factors(inputs.train, sums=False)
    Fte = build_factors(inputs.test, sums=False)
    Ztr, Zte, std_info = standardize_global(Ftr, Fte, concat=False)
    index_tr = Ztr @ W_FIXED
    index_te = Zte @ W_FIXED
    oof = np.zeros(len(index_tr))
    fold_intercepts = {}
    for k in sorted(np.unique(folds)):
        fold_intercepts[f"fold_{int(k)}"] = fit_fixed_intercept(index_tr[folds != k], inputs.y[folds != k])
        c = fold_intercepts[f"fold_{int(k)}"]
        oof[folds == k] = norm.cdf(index_tr[folds == k] + c)
    c_full = fit_fixed_intercept(index_tr, inputs.y)
    return {
        "name": "m67_structural_probit_fixed_train_only_mle_intercept",
        "oof": oof,
        "test": norm.cdf(index_te + c_full),
        "info": {
            "variants": "m67",
            "weights": WEIGHTS.tolist(),
            "noise_sd": NOISE_SD,
            "standardization": std_info,
            "fold_intercepts": fold_intercepts,
            "full_intercept": c_full,
            "uses_test_features": False,
            "uses_test_labels": False,
            "uses_labels_for_fit": True,
        },
    }


def predict_m66_cv(inputs: Inputs, folds: np.ndarray) -> dict:
    """m66: train-only caps/z, free 8-parameter probit fit, fold-scoped."""
    Ftr = build_factors(inputs.train, sums=False)
    Fte = build_factors(inputs.test, sums=False)
    Ztr, Zte, std_info = standardize_global(Ftr, Fte, concat=False)
    oof = np.zeros(len(Ztr))
    weights = np.zeros((5, 7))
    intercepts = np.zeros(5)
    converged = []
    nits = []
    for k in sorted(np.unique(folds)):
        tr = folds != k
        w, c, ok, nit = fit_free_probit(Ztr[tr], inputs.y[tr])
        weights[int(k)] = w
        intercepts[int(k)] = c
        converged.append(ok)
        nits.append(nit)
        oof[folds == k] = norm.cdf(Ztr[folds == k] @ w + c)
    w_full, c_full, ok_full, nit_full = fit_free_probit(Ztr, inputs.y)
    return {
        "name": "m66_structural_probit_free_weights_train_only",
        "oof": oof,
        "test": norm.cdf(Zte @ w_full + c_full),
        "info": {
            "variants": "m66",
            "fold_weights": weights.tolist(),
            "fold_intercepts": intercepts.tolist(),
            "fold_converged": [bool(x) for x in converged],
            "fold_nit": [int(x) for x in nits],
            "full_weights": w_full.tolist(),
            "full_intercept": c_full,
            "full_converged": ok_full,
            "full_nit": nit_full,
            "standardization": std_info,
            "uses_test_features": False,
            "uses_test_labels": False,
            "uses_labels_for_fit": True,
        },
    }


def predict_m69_free_cv(inputs: Inputs, folds: np.ndarray) -> dict:
    """Free probit slopes on snapshot-z features, still calibrated to 15% per snapshot."""
    Ftr = build_factors(inputs.train, sums=True)
    Fte = build_factors(inputs.test, sums=True)
    snap_tr, snap_te = train_snapshots(len(Ftr)), test_snapshots(len(Fte))
    Ztr, Zte, std_info = standardize_snapshots(Ftr, Fte, snap_tr, snap_te, concat=True)
    oof = np.zeros(len(Ztr))
    weights = np.zeros((5, 7))
    intercepts = np.zeros(5)
    converged = []
    nits = []
    for k in sorted(np.unique(folds)):
        tr_all = folds != k
        w, c, ok, nit = fit_free_probit(Ztr[tr_all], inputs.y[tr_all])
        weights[int(k)] = w
        intercepts[int(k)] = c
        converged.append(ok)
        nits.append(nit)
        for s in np.unique(snap_tr):
            m_tr = tr_all & (snap_tr == s)
            m_val = (folds == k) & (snap_tr == s)
            if not m_val.any():
                continue
            e_tr = Ztr[m_tr] @ w
            cs = at15(e_tr)
            oof[m_val] = norm.cdf(Ztr[m_val] @ w + cs)
    w_full, c_full, ok_full, nit_full = fit_free_probit(Ztr, inputs.y)
    p_te = np.empty(len(Zte))
    for s in np.unique(snap_te):
        m = snap_te == s
        e = Zte[m] @ w_full
        cs = at15(e)
        p_te[m] = norm.cdf(e + cs)
    return {
        "name": "m69free_structural_probit_free_weights_snapshot15",
        "oof": oof,
        "test": p_te,
        "info": {
            "variants": "m69_free_weights",
            "fold_weights": weights.tolist(),
            "fold_global_intercepts": intercepts.tolist(),
            "fold_converged": [bool(x) for x in converged],
            "fold_nit": [int(x) for x in nits],
            "full_weights": w_full.tolist(),
            "full_global_intercept": c_full,
            "full_converged": ok_full,
            "full_nit": nit_full,
            "standardization": std_info,
            "uses_test_features": True,
            "uses_test_labels": False,
            "uses_labels_for_fit": True,
            "label_prior": BASE_RATE,
        },
    }


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
