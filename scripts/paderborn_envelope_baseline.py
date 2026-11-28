#!/usr/bin/env python3
"""
Paderborn A1 Classical Envelope Baseline.
Default mode runs strictly on train and validation data (no test data loaded,
predicted, scored, or saved). Pass --score-test only at authorized evaluation.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.signal import hilbert
from scipy.stats import kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "paderborn"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "selected_rf_200" / "paderborn"

FS = 16_000
WINDOW_SIZE = 2048
SHAFT_HZ = 1500.0 / 60.0
BPFO_RATIO = 3.054
BPFI_RATIO = 4.946
BPFO = BPFO_RATIO * SHAFT_HZ
BPFI = BPFI_RATIO * SHAFT_HZ
HARMONICS = (1, 2, 3)
BANDWIDTH_HZ = 5.0
RANDOM_STATE = 22

TRAIN_BEARINGS = {"K001", "K002", "KA01", "KA03", "KI01"}
VALIDATION_BEARINGS = {"K003", "KA05", "KI03"}
TEST_BEARINGS = {"K004", "KA04", "KA15", "KA22", "KI04", "KI16"}

LABEL_MAP = {
    "healthy": "healthy",
    "outer_artificial": "outer",
    "outer_natural": "outer",
    "inner_artificial": "inner",
    "inner_natural": "inner",
}


def get_partition(bearing_id: str) -> str:
    if bearing_id in TRAIN_BEARINGS:
        return "train"
    if bearing_id in VALIDATION_BEARINGS:
        return "validation"
    if bearing_id in TEST_BEARINGS:
        return "test"
    raise ValueError(f"Unknown bearing: {bearing_id}")


def envelope_features(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    rms = np.sqrt(np.mean(x ** 2))
    kurt = kurtosis(x, fisher=False, bias=False)
    analytic = hilbert(x)
    envelope = np.abs(analytic)
    envelope = envelope - np.mean(envelope)
    spectrum = np.abs(np.fft.rfft(envelope))
    freqs = np.fft.rfftfreq(len(envelope), d=1.0 / FS)
    features = [rms, kurt]
    for base_frequency in (BPFO, BPFI):
        for harmonic in HARMONICS:
            target = base_frequency * harmonic
            mask = (freqs >= target - BANDWIDTH_HZ) & (freqs <= target + BANDWIDTH_HZ)
            energy = np.sum(spectrum[mask] ** 2) if np.any(mask) else 0.0
            features.append(energy)
    return np.asarray(features, dtype=np.float64)


def load_partitions(allowed_splits: tuple[str, ...]):
    rows = []
    for path in sorted(DATA_DIR.rglob("*.npz")):
        if path.parent.name.startswith("baseline"):
            continue
        with np.load(path, allow_pickle=True) as data:
            bearing_id = str(data["bearing_id"].item())
            split = get_partition(bearing_id)
            if split not in allowed_splits:
                continue
            original_label = str(data["label"].item())
            label = LABEL_MAP[original_label]
            X = data["X"]
            for window_index, window in enumerate(X):
                rows.append({
                    "bearing_id": bearing_id,
                    "label": label,
                    "original_label": original_label,
                    "split": split,
                    "window_index": window_index,
                    "signal": window,
                })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--score-test", action="store_true", help="Load and score test partition (authorized freeze only).")
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    allowed = ("train", "validation", "test") if args.score_test else ("train", "validation")
    rows = load_partitions(allowed)

    t0 = time.perf_counter()
    X = np.vstack([envelope_features(r["signal"]) for r in rows])
    extraction_s = time.perf_counter() - t0
    meta = pd.DataFrame([{k: v for k, v in r.items() if k != "signal"} for r in rows])

    tr_m = meta["split"] == "train"
    va_m = meta["split"] == "validation"
    X_tr, y_tr = X[tr_m], meta.loc[tr_m, "label"].to_numpy()
    X_va, y_va = X[va_m], meta.loc[va_m, "label"].to_numpy()

    fit_t0 = time.perf_counter()
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    clf = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )
    clf.fit(X_tr_s, y_tr)
    fit_s = time.perf_counter() - fit_t0

    va_pred = clf.predict(scaler.transform(X_va))
    va_acc = float(accuracy_score(y_va, va_pred))
    va_f1 = float(f1_score(y_va, va_pred, labels=["healthy", "outer", "inner"], average="macro", zero_division=0))

    joblib.dump({"scaler": scaler, "classifier": clf, "max_depth": args.max_depth, "n_estimators": args.n_estimators}, out_dir / "selected_rf.joblib")
    val_df = meta.loc[va_m].copy()
    val_df["prediction"] = va_pred
    val_df.to_csv(out_dir / "paderborn_val_predictions.csv", index=False)

    summary = {
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "train_windows": int(len(y_tr)),
        "validation_windows": int(len(y_va)),
        "extraction_seconds": extraction_s,
        "fit_seconds": fit_s,
        "validation": {
            "accuracy": va_acc,
            "macro_f1": va_f1,
            "confusion_matrix": confusion_matrix(y_va, va_pred, labels=["healthy", "outer", "inner"]).tolist(),
        },
        "test_scored": bool(args.score_test),
    }

    if args.score_test:
        te_m = meta["split"] == "test"
        X_te, y_te = X[te_m], meta.loc[te_m, "label"].to_numpy()
        te_pred = clf.predict(scaler.transform(X_te))
        summary["test"] = {
            "accuracy": float(accuracy_score(y_te, te_pred)),
            "macro_f1": float(f1_score(y_te, te_pred, labels=["healthy", "outer", "inner"], average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_te, te_pred, labels=["healthy", "outer", "inner"]).tolist(),
        }
        te_df = meta.loc[te_m].copy()
        te_df["prediction"] = te_pred
        te_df.to_csv(out_dir / "paderborn_test_predictions.csv", index=False)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Paderborn RF (trees={args.n_estimators}, depth={args.max_depth}) | val_acc={va_acc:.6f} | val_F1={va_f1:.6f} | fit={fit_s:.4f}s")


if __name__ == "__main__":
    main()
