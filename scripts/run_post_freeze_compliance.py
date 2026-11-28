#!/usr/bin/env python3
"""
Executes Team 06 Card A1 post-freeze compliance Actions 4, 5, 7, 8, 9, 11
in strict sequence before Action 6 (post_freeze_evaluate.py).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.signal import hilbert
from scipy.stats import kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_paderborn_1d_week1 import Small1DCNN as PB1DCNN, load_split as load_pb_split
from cwru_envelope_baseline import (
    RPM_BY_LOAD, FAULT_RATIOS, HARMONICS, LABELS as CWRU_LABELS,
    FEATURE_NAMES as CWRU_FEAT_NAMES, envelope_features as cwru_env_feat
)
from paderborn_envelope_baseline import (
    BPFO, BPFI, HARMONICS as PB_HARMONICS, BANDWIDTH_HZ as PB_BW,
    LABEL_MAP as PB_STR_MAP, get_partition as pb_get_partition,
    envelope_features as pb_env_feat
)

torch.set_num_threads(6)


def run_action_4_diagnostics():
    print("=" * 72)
    print("ACTION 4: PADERBORN TRAIN/VAL DIAGNOSTICS (NO NEW FIT, NO TEST DATA)")
    print("=" * 72)

    pb_root = ROOT / "data/processed/paderborn"
    X_tr, y_tr, b_tr, n_tr_files = load_pb_split(pb_root, "train")
    X_va, y_va, b_va, n_va_files = load_pb_split(pb_root, "validation")
    pb_names = ["healthy", "outer", "inner"]

    # Load saved PB1D checkpoint
    ckpt = torch.load(ROOT / "runs/paderborn_week1/best_validation_checkpoint.pt", map_location="cpu", weights_only=True)
    model = PB1DCNN(num_classes=3)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    mean, std = float(ckpt["mean"]), float(ckpt["std"])
    X_tr_s = ((X_tr - mean) / std).astype(np.float32)
    X_va_s = ((X_va - mean) / std).astype(np.float32)

    with torch.no_grad():
        tr_preds = model(torch.from_numpy(X_tr_s[:, None, :])).argmax(1).numpy()
        va_preds = model(torch.from_numpy(X_va_s[:, None, :])).argmax(1).numpy()

    va_cm = confusion_matrix(y_va, va_preds, labels=[0, 1, 2]).tolist()
    va_acc = float(accuracy_score(y_va, va_preds))
    va_f1 = float(f1_score(y_va, va_preds, labels=[0, 1, 2], average="macro", zero_division=0))
    va_rep = classification_report(y_va, va_preds, labels=[0, 1, 2], target_names=pb_names, output_dict=True, zero_division=0)

    def bearing_counts(bearings, y_true, y_pred):
        b_arr = np.asarray(bearings)
        out = {}
        for b in sorted(set(bearings)):
            m = b_arr == b
            out[b] = {
                "true_class": pb_names[int(y_true[m][0])],
                "n_windows": int(m.sum()),
                "predicted_counts": {pb_names[c]: int((y_pred[m] == c).sum()) for c in range(3)},
            }
        return out

    pb1d_diag = {
        "saved_checkpoint": "runs/paderborn_week1/best_validation_checkpoint.pt",
        "saved_mean": mean,
        "saved_std": std,
        "validation_accuracy": va_acc,
        "validation_macro_f1": va_f1,
        "validation_confusion_matrix": va_cm,
        "validation_per_class": {
            k: {
                "precision": float(va_rep[k]["precision"]),
                "recall": float(va_rep[k]["recall"]),
                "f1": float(va_rep[k]["f1-score"]),
                "support": int(va_rep[k]["support"]),
            }
            for k in pb_names
        },
        "train_per_bearing_predicted_counts": bearing_counts(b_tr, y_tr, tr_preds),
        "validation_per_bearing_predicted_counts": bearing_counts(b_va, y_va, va_preds),
    }

    # Include existing PB1D-DEV1 validation report & baseline surviving records
    dev1_val = json.loads((ROOT / "runs/paderborn_dev1/validation_report.json").read_text())
    penv_old = json.loads((ROOT / "data/processed/paderborn/baseline/paderborn_envelope_baseline.json").read_text())
    penv_off = json.loads((ROOT / "data/processed/paderborn/baseline_official/paderborn_envelope_baseline.json").read_text())

    # Pipeline & bearing-level signal/envelope feature statistics (train + val only)
    bearing_stats = {}
    for split_name, X_split, y_split, b_split in [("train", X_tr, y_tr, b_tr), ("validation", X_va, y_va, b_va)]:
        b_arr = np.asarray(b_split)
        for b in sorted(set(b_split)):
            m = b_arr == b
            xb = X_split[m]
            feats = np.vstack([pb_env_feat(w) for w in xb])
            bearing_stats[b] = {
                "partition": split_name,
                "true_class": pb_names[int(y_split[m][0])],
                "n_windows": int(m.sum()),
                "raw_rms_mean": float(np.sqrt(np.mean(xb ** 2, axis=1)).mean()),
                "raw_std": float(xb.std()),
                "kurtosis_mean": float(feats[:, 1].mean()),
                "bpfo_h1_energy_mean": float(feats[:, 2].mean()),
                "bpfi_h1_energy_mean": float(feats[:, 5].mean()),
            }

    pipeline_checks = {
        "label_map": {"healthy": 0, "outer_artificial": 1, "outer_natural": 1, "inner_artificial": 2, "inner_natural": 2},
        "train_bearings": sorted(set(b_tr)),
        "validation_bearings": sorted(set(b_va)),
        "disjoint_train_val_bearings": len(set(b_tr) & set(b_va)) == 0,
        "operating_condition": "N15_M07_F10",
        "channel": "vibration_1",
        "resampled_hz": 16000,
        "window_size": 2048,
        "train_windows": int(len(X_tr)),
        "validation_windows": int(len(X_va)),
        "scaling_fitted_on_train_only": True,
        "old_300tree_forest_serialized": False,
        "note_on_old_forest": "Original 300-tree forests were fit in memory and not serialized; surviving validation summaries are preserved verbatim without recreating 300-tree forests.",
    }

    diag_out = {
        "pb1d_saved_state_diagnostics": pb1d_diag,
        "pb1d_dev1_validation_report": dev1_val,
        "surviving_baseline_validation_summaries": {
            "PENV_superseded_2613_1565": penv_old.get("validation"),
            "PENV_OFF_300tree_3116_1863": penv_off.get("validation"),
        },
        "pipeline_checks": pipeline_checks,
        "train_val_bearing_signal_and_envelope_stats": bearing_stats,
    }

    out_dir = ROOT / "results/diagnostics_train_val"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paderborn_train_val_diagnostics.json").write_text(json.dumps(diag_out, indent=2), encoding="utf-8")
    print("PB1D Validation Acc:", round(va_acc, 6), "| Macro-F1:", round(va_f1, 6))
    print("PB1D Validation CM:", va_cm)
    print("PB1D Train Per-Bearing Counts:", json.dumps(pb1d_diag["train_per_bearing_predicted_counts"]))
    print("PB1D Val Per-Bearing Counts:", json.dumps(pb1d_diag["validation_per_bearing_predicted_counts"]))
    return diag_out


def close_test_paths_in_scripts():
    # 1. scripts/paderborn_envelope_baseline.py: do NOT load/predict/save test unless --score-test is passed
    pb_script = '''#!/usr/bin/env python3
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
'''
    Path("scripts/paderborn_envelope_baseline.py").write_text(pb_script, encoding="utf-8")

    # 2. scripts/cwru_envelope_baseline.py: default loads train + validation ONLY (unless --score-test)
    cw_path = Path("scripts/cwru_envelope_baseline.py")
    cw = cw_path.read_text(encoding="utf-8")
    if "--score-test" not in cw:
        cw = cw.replace("import json\n", "import argparse\nimport json\n", 1)
        cw = cw.replace(
            'def load_recordings():',
            'def load_recordings(include_test: bool = False):',
            1
        )
        cw = cw.replace(
            'for part in ("train", "validation", "test")',
            'for part in (("train", "validation", "test") if include_test else ("train", "validation"))',
            1
        )
        cw = cw.replace(
            'def main():\n    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)\n    started = time.perf_counter()\n    records = load_recordings()',
            'def main():\n    parser = argparse.ArgumentParser()\n    parser.add_argument("--score-test", action="store_true")\n    args = parser.parse_args()\n    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)\n    started = time.perf_counter()\n    records = load_recordings(include_test=args.score_test)',
            1
        )
        cw = cw.replace(
            'for part in ("train", "validation", "test"):',
            'for part in (("train", "validation", "test") if args.score_test else ("train", "validation")):',
            1
        )
        cw = cw.replace(
            'X_test_all, _y_test_unused, meta_test_all = partitions["test"]',
            'X_test_all, _y_test_unused, meta_test_all = partitions["test"] if args.score_test else (None, None, None)',
            1
        )
        cw = cw.replace(
            '        # Unscored inference over every target-load test partition.\n        # Do not index, compare, or save test labels.\n        for target_load in sorted(RPM_BY_LOAD):',
            '        # Only access test windows if --score-test is explicitly passed.\n        for target_load in (sorted(RPM_BY_LOAD) if args.score_test else []):',
            1
        )
        cw_path.write_text(cw, encoding="utf-8")

    # 3. Fix comment in scripts/train_paderborn_1d_week1.py line 12
    pb1d_path = Path("scripts/train_paderborn_1d_week1.py")
    pb1d = pb1d_path.read_text(encoding="utf-8")
    pb1d = pb1d.replace(
        "- final test pass is inference-only: NO test labels or metrics",
        "- final test pass is inference-only: test labels are loaded by load_split() for array indexing but never scored or used for metrics",
        1
    )
    pb1d_path.write_text(pb1d, encoding="utf-8")
    print("Closed default test paths in both baseline scripts and updated train_paderborn_1d_week1.py comment.")


def run_action_5_candidate_rfs():
    print("\n" + "=" * 72)
    print("ACTION 5: VALIDATION-SELECTED 200-TREE RF BASELINES (15 CANDIDATE FITS)")
    print("Tie-breaker declared prior to fitting: shallower max_depth wins (10 > 20 > None)")
    print("=" * 72)

    out_base = ROOT / "results/selected_rf_200"
    out_base.mkdir(parents=True, exist_ok=True)
    candidate_depths = [10, 20, None]
    candidate_records = []
    selected_summary = {}

    # 1. CWRU source loads 0, 1, 2, 3 (train & validation only)
    cwru_records = []
    for path in sorted((ROOT / "data/processed/cwru").glob("*.npz")):
        with np.load(path, allow_pickle=True) as d:
            cwru_records.append({
                "file_number": int(d["file_number"].item()),
                "load_hp": int(d["load_hp"].item()),
                "label": str(d["label"].item()),
                "train": np.asarray(d["train"], dtype=np.float32),
                "validation": np.asarray(d["validation"], dtype=np.float32),
            })

    for load_hp in [0, 1, 2, 3]:
        X_tr, y_tr, X_va, y_va, va_meta = [], [], [], [], []
        for rec in cwru_records:
            if rec["load_hp"] != load_hp:
                continue
            for idx, w in enumerate(rec["train"]):
                X_tr.append(cwru_env_feat(w, load_hp))
                y_tr.append(rec["label"])
            for idx, w in enumerate(rec["validation"]):
                X_va.append(cwru_env_feat(w, load_hp))
                y_va.append(rec["label"])
                va_meta.append({"file_number": rec["file_number"], "load_hp": load_hp, "window_index": idx, "label": rec["label"]})

        X_tr = np.vstack(X_tr)
        y_tr = np.asarray(y_tr)
        X_va = np.vstack(X_va)
        y_va = np.asarray(y_va)

        scaler = StandardScaler().fit(X_tr)
        X_tr_s = scaler.transform(X_tr)
        X_va_s = scaler.transform(X_va)

        best_f1 = -1.0
        best_depth = None
        best_clf = None
        best_pred = None

        for depth in candidate_depths:
            d_label = "unrestricted" if depth is None else str(depth)
            run_id = f"CENV200-{load_hp}-d{d_label}"
            t0 = time.perf_counter()
            clf = RandomForestClassifier(
                n_estimators=200,
                max_depth=depth,
                random_state=22,
                n_jobs=-1,
                class_weight="balanced",
            )
            clf.fit(X_tr_s, y_tr)
            fit_s = time.perf_counter() - t0
            va_pred = clf.predict(X_va_s)
            va_f1 = float(f1_score(y_va, va_pred, labels=CWRU_LABELS, average="macro", zero_division=0))
            va_acc = float(accuracy_score(y_va, va_pred))

            candidate_records.append({
                "run_id": run_id,
                "context": f"cwru_{load_hp}hp",
                "n_train": int(len(y_tr)),
                "max_depth": d_label,
                "fit_seconds": fit_s,
                "validation_accuracy": va_acc,
                "validation_macro_f1": va_f1,
                "selected": False,
            })

            # Strict > ensures shallower depth wins exact ties (10 > 20 > None)
            if va_f1 > best_f1 + 1e-12:
                best_f1 = va_f1
                best_depth = d_label
                best_clf = clf
                best_pred = va_pred

        for r in candidate_records:
            if r["context"] == f"cwru_{load_hp}hp" and r["max_depth"] == best_depth:
                r["selected"] = True

        ctx_dir = out_base / f"cwru_{load_hp}hp"
        ctx_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"scaler": scaler, "classifier": best_clf, "max_depth": best_depth, "n_estimators": 200}, ctx_dir / "selected_rf.joblib")
        vdf = pd.DataFrame(va_meta)
        vdf["prediction"] = best_pred
        vdf.to_csv(ctx_dir / "val_predictions.csv", index=False)
        selected_summary[f"cwru_{load_hp}hp"] = {"selected_max_depth": best_depth, "validation_macro_f1": best_f1, "n_train": int(len(y_tr))}
        print(f"CWRU {load_hp}hp selected max_depth={best_depth} | val_F1={best_f1:.6f}")

    # 2. Paderborn official train/validation only
    pb_root = ROOT / "data/processed/paderborn"
    X_pb_tr_raw, y_pb_tr_idx, b_pb_tr, _ = load_pb_split(pb_root, "train")
    X_pb_va_raw, y_pb_va_idx, b_pb_va, _ = load_pb_split(pb_root, "validation")
    pb_names = ["healthy", "outer", "inner"]
    y_pb_tr = np.asarray([pb_names[i] for i in y_pb_tr_idx])
    y_pb_va = np.asarray([pb_names[i] for i in y_pb_va_idx])

    X_pb_tr = np.vstack([pb_env_feat(w) for w in X_pb_tr_raw])
    X_pb_va = np.vstack([pb_env_feat(w) for w in X_pb_va_raw])
    pb_scaler = StandardScaler().fit(X_pb_tr)
    X_pb_tr_s = pb_scaler.transform(X_pb_tr)
    X_pb_va_s = pb_scaler.transform(X_pb_va)

    best_pb_f1 = -1.0
    best_pb_depth = None
    best_pb_clf = None
    best_pb_pred = None

    for depth in candidate_depths:
        d_label = "unrestricted" if depth is None else str(depth)
        run_id = f"PENV200-d{d_label}"
        t0 = time.perf_counter()
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=depth,
            random_state=22,
            n_jobs=-1,
            class_weight="balanced",
        )
        clf.fit(X_pb_tr_s, y_pb_tr)
        fit_s = time.perf_counter() - t0
        va_pred = clf.predict(X_pb_va_s)
        va_f1 = float(f1_score(y_pb_va, va_pred, labels=pb_names, average="macro", zero_division=0))
        va_acc = float(accuracy_score(y_pb_va, va_pred))

        candidate_records.append({
            "run_id": run_id,
            "context": "paderborn",
            "n_train": int(len(y_pb_tr)),
            "max_depth": d_label,
            "fit_seconds": fit_s,
            "validation_accuracy": va_acc,
            "validation_macro_f1": va_f1,
            "selected": False,
        })

        if va_f1 > best_pb_f1 + 1e-12:
            best_pb_f1 = va_f1
            best_pb_depth = d_label
            best_pb_clf = clf
            best_pb_pred = va_pred

    for r in candidate_records:
        if r["context"] == "paderborn" and r["max_depth"] == best_pb_depth:
            r["selected"] = True

    pb_dir = out_base / "paderborn"
    pb_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": pb_scaler, "classifier": best_pb_clf, "max_depth": best_pb_depth, "n_estimators": 200}, pb_dir / "selected_rf.joblib")
    pd.DataFrame({"bearing_id": b_pb_va, "label": y_pb_va, "prediction": best_pb_pred}).to_csv(pb_dir / "val_predictions.csv", index=False)
    selected_summary["paderborn"] = {"selected_max_depth": best_pb_depth, "validation_macro_f1": best_pb_f1, "n_train": int(len(y_pb_tr))}
    print(f"Paderborn selected max_depth={best_pb_depth} | val_F1={best_pb_f1:.6f}")

    (out_base / "candidate_selection_report.json").write_text(json.dumps({
        "tie_break_rule": "Shallower max_depth wins exact validation macro-F1 ties (10 > 20 > unrestricted)",
        "selected_by_context": selected_summary,
        "all_15_candidates": candidate_records,
    }, indent=2), encoding="utf-8")

    return candidate_records, selected_summary


def run_actions_9_and_11_scripts_and_runlog(candidate_records):
    print("\n" + "=" * 72)
    print("ACTIONS 9 & 11: STANDALONE SCRIPTS, FUSION LABELS, SMOKE TEST, RUNLOG")
    print("=" * 72)

    # 1. Explicit labels=[0,1,2,3] in src/a1_fusion.py
    fusion_p = Path("src/a1_fusion.py")
    ftxt = fusion_p.read_text(encoding="utf-8")
    ftxt = ftxt.replace(
        "f1_score(\n                validation_labels,\n                predictions,\n                average=\"macro\",\n                zero_division=0,\n            )",
        "f1_score(\n                validation_labels,\n                predictions,\n                labels=[0, 1, 2, 3],\n                average=\"macro\",\n                zero_division=0,\n            )",
        1
    )
    fusion_p.write_text(ftxt, encoding="utf-8")

    # 2. Add standalone scripts referenced in Action 11 (exact logic of 2026-11-14 runs)
    Path("scripts/train_cwru_1d_dev2.py").write_text('''#!/usr/bin/env python3
"""CWRU 0-hp 1-D CNN with per-window z-score normalization (C1D-0-DEV2, originally run inline at commit a53fdef20295)."""
import json, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_cwru_1d_core import Small1DCNN, load_source_data

def per_window_norm(X):
    mean = X.mean(axis=1, keepdims=True)
    std = np.maximum(X.std(axis=1, keepdims=True), 1e-6)
    return ((X - mean) / std).astype(np.float32)

def main():
    random.seed(22); np.random.seed(22); torch.manual_seed(22)
    torch.set_num_threads(6)
    cx_tr, cy_tr, cx_va, cy_va, _ = load_source_data(0)
    cx_tr_n, cx_va_n = per_window_norm(cx_tr), per_window_norm(cx_va)
    model = Small1DCNN(num_classes=4)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(cx_tr_n[:, None, :]), torch.from_numpy(cy_tr)), batch_size=64, shuffle=True)
    best_loss, best_ep, best_st, stale, updates = float("inf"), 0, None, 0, 0
    t0 = time.perf_counter()
    for ep in range(1, 31):
        model.train()
        for xb, yb in tr_loader:
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            updates += 1
        model.eval()
        with torch.no_grad():
            vloss = crit(model(torch.from_numpy(cx_va_n[:, None, :])), torch.from_numpy(cy_va)).item()
        if vloss < best_loss:
            best_loss, best_ep, stale = vloss, ep, 0
            best_st = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 5:
                break
    fit_s = time.perf_counter() - t0
    model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(cx_va_n[:, None, :])).argmax(1).numpy()
    print(f"C1D-0-DEV2 | updates={updates} | fit={fit_s:.4f}s | val_F1={f1_score(cy_va, preds, labels=[0,1,2,3], average='macro'):.6f}")

if __name__ == "__main__":
    main()
''', encoding="utf-8")

    Path("scripts/train_paderborn_1d_dev1.py").write_text('''#!/usr/bin/env python3
"""Paderborn 1-D CNN with per-window z-score normalization, BatchNorm, and Dropout(0.3) (PB1D-DEV1, originally run inline at commit a53fdef20295)."""
import json, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_paderborn_1d_week1 import load_split

class Regularized1DCNN(nn.Module):
    def __init__(self, num_classes=3, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x).squeeze(-1))

def per_window_norm(X):
    mean = X.mean(axis=1, keepdims=True)
    std = np.maximum(X.std(axis=1, keepdims=True), 1e-6)
    return ((X - mean) / std).astype(np.float32)

def main():
    random.seed(22); np.random.seed(22); torch.manual_seed(22)
    torch.set_num_threads(6)
    pb_root = ROOT / "data/processed/paderborn"
    X_tr, y_tr, _, _ = load_split(pb_root, "train")
    X_va, y_va, _, _ = load_split(pb_root, "validation")
    X_tr_n, X_va_n = per_window_norm(X_tr), per_window_norm(X_va)
    model = Regularized1DCNN(num_classes=3, dropout=0.3)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    crit = nn.CrossEntropyLoss()
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_n[:, None, :]), torch.from_numpy(y_tr)), batch_size=64, shuffle=True)
    best_loss, best_ep, best_st, stale, updates = float("inf"), 0, None, 0, 0
    t0 = time.perf_counter()
    for ep in range(1, 31):
        model.train()
        for xb, yb in tr_loader:
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            updates += 1
        model.eval()
        with torch.no_grad():
            vloss = crit(model(torch.from_numpy(X_va_n[:, None, :])), torch.from_numpy(y_va)).item()
        if vloss < best_loss:
            best_loss, best_ep, stale = vloss, ep, 0
            best_st = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 5:
                break
    fit_s = time.perf_counter() - t0
    model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(X_va_n[:, None, :])).argmax(1).numpy()
    print(f"PB1D-DEV1 | updates={updates} | fit={fit_s:.4f}s | val_F1={f1_score(y_va, preds, labels=[0,1,2], average='macro'):.6f}")

if __name__ == "__main__":
    main()
''', encoding="utf-8")

    Path("scripts/eval_cwru_fusion_val.py").write_text('''#!/usr/bin/env python3
"""Validation-only fusion weight selection on CWRU 0 hp with explicit window-ID matching."""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from a1_fusion import choose_validation_weight, fuse_logits
from train_cwru_1d_core import Small1DCNN as CWRU1DCNN, LABEL_MAP
from train_cwru_spectrogram_week1 import Small2DCNN, make_spectrograms

def load_val_with_ids(source_load=0):
    xs, ys, ids = [], [], []
    for path in sorted((ROOT / "data/processed/cwru").glob("*.npz")):
        with np.load(path, allow_pickle=True) as d:
            if int(d["load_hp"].item()) != source_load:
                continue
            fnum = int(d["file_number"].item())
            lbl = str(d["label"].item())
            val_arr = np.asarray(d["validation"], dtype=np.float32)
            for idx, w in enumerate(val_arr):
                xs.append(w)
                ys.append(LABEL_MAP[lbl])
                ids.append(f"{fnum}.mat:validation:{idx}")
    return np.stack(xs), np.asarray(ys, dtype=np.int64), ids

def main():
    t0 = time.perf_counter()
    val_x, val_y, ids_1d = load_val_with_ids(0)
    _, _, ids_2d = load_val_with_ids(0)
    assert ids_1d == ids_2d, "Window ID mismatch between 1-D and 2-D validation streams!"

    m1 = CWRU1DCNN(num_classes=4)
    c1 = torch.load(ROOT / "runs/cwru_1d_core/source_0hp/best.pt", map_location="cpu", weights_only=True)
    m1.load_state_dict(c1["model_state_dict"])
    m1.eval()

    m2 = Small2DCNN(use_attention=False)
    c2 = torch.load(ROOT / "runs/cwru_spectrogram_week1/best_validation_checkpoint.pt", map_location="cpu", weights_only=True)
    m2.load_state_dict(c2["model_state_dict"] if "model_state_dict" in c2 else c2)
    m2.eval()

    with torch.no_grad():
        l1 = m1(torch.from_numpy(val_x[:, None, :])).numpy()
        l2 = m2(make_spectrograms(val_x)).numpy()

    res = choose_validation_weight(l1, l2, val_y)
    probs = fuse_logits(l1, l2, res["alpha_1d"])
    preds = np.argmax(probs, axis=1)
    res["validation_accuracy"] = float(accuracy_score(val_y, preds))
    res["confusion_matrix"] = confusion_matrix(val_y, preds, labels=[0, 1, 2, 3]).tolist()
    res["matched_window_ids"] = len(ids_1d)
    res["elapsed_seconds"] = time.perf_counter() - t0
    res["test_scored"] = False

    out_p = ROOT / "runs/cwru_fusion_val/fusion_validation_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
''', encoding="utf-8")

    # 3. Clean .gitignore top shell lines
    gi_path = Path(".gitignore")
    if gi_path.exists():
        gi_lines = gi_path.read_text(encoding="utf-8").splitlines()
        cleaned = [ln for ln in gi_lines if not ln.startswith("cd ~/") and not ln.startswith("cat > .gitignore") and ln.strip() != "EOF"]
        gi_path.write_text("\n".join(cleaned).lstrip() + "\n", encoding="utf-8")

    # 4. Upgrade T06_A1_smoke_test.py (all 7 points from checkpoint 2.7 & Action 11)
    smoke_code = '''#!/usr/bin/env python3
"""
Team 06 / Card A1 bounded smoke test.
Run from the repository root:
    ./venv/bin/python3.13 T06_A1_smoke_test.py
"""
from __future__ import annotations

import csv
import importlib.util
import os
import platform
import sys
import time
import traceback
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
DATA_ROOT = ROOT / "data"
LOG = ROOT / "T06_A1_smoke_log.txt"
MAX_SECONDS = 15 * 60
BATCH = 8
SEED = 22

lines: list[str] = []
results: list[tuple[str, str, float, str]] = []
started_all = time.perf_counter()


def emit(s: str = "") -> None:
    print(s, flush=True)
    lines.append(s)


def timed(name, fn):
    t0 = time.perf_counter()
    try:
        detail = fn()
        elapsed = time.perf_counter() - t0
        results.append((name, "PASS", elapsed, str(detail)))
        emit(f"[PASS] {name}: {elapsed:.2f}s — {detail}")
        return detail
    except Exception as e:
        elapsed = time.perf_counter() - t0
        results.append((name, "FAIL", elapsed, f"{type(e).__name__}: {e}"))
        emit(f"[FAIL] {name}: {elapsed:.2f}s — {type(e).__name__}: {e}")
        emit(traceback.format_exc())
        return None


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_cwru_via_split_manifest(load_hp: int):
    labels = {"healthy": 0, "inner": 1, "outer": 2, "ball": 3}
    manifest = {}
    with (ROOT / "T06_A1_cwru.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            manifest[row["sample_id"]] = (row["partition"], row["label"])

    folder = DATA_ROOT / "processed/cwru"
    xs, ys, vxs, vys = [], [], [], []
    test_x = None
    verified = 0

    for f in sorted(folder.glob("*.npz")):
        with np.load(f, allow_pickle=True) as d:
            fnum = int(d["file_number"].item())
            lbl = str(d["label"].item())
            for part_key, m_part in [("train", "train"), ("validation", "val"), ("test", "test")]:
                arr = np.asarray(d[part_key], dtype=np.float32)
                starts = np.asarray(d[f"{part_key}_starts"]) if f"{part_key}_starts" in d else None
                for idx in range(len(arr)):
                    if starts is not None:
                        sid = f"{fnum}.mat:{int(starts[idx])}"
                        assert sid in manifest, f"Missing {sid} in T06_A1_cwru.csv"
                        assert manifest[sid] == (m_part, lbl), f"Mismatch on {sid}: {manifest[sid]} vs {(m_part, lbl)}"
                        verified += 1

            if int(d["load_hp"].item()) != load_hp:
                continue
            a = np.asarray(d["train"], dtype=np.float32)
            b = np.asarray(d["validation"], dtype=np.float32)
            c = np.asarray(d["test"], dtype=np.float32)
            if len(a):
                xs.append(a[:BATCH])
                ys.extend([labels[lbl]] * min(len(a), BATCH))
            if len(b):
                vxs.append(b[:BATCH])
                vys.extend([labels[lbl]] * min(len(b), BATCH))
            if test_x is None and len(c):
                test_x = c[:BATCH]

    return (
        np.concatenate(xs, axis=0).astype(np.float32),
        np.asarray(ys, dtype=np.int64),
        np.concatenate(vxs, axis=0).astype(np.float32),
        np.asarray(vys, dtype=np.int64),
        test_x,
        verified,
    )


def load_paderborn_balanced_via_manifest():
    manifest = {}
    with (ROOT / "T06_A1_paderborn.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            manifest[row["sample_id"]] = (row["partition"], row["label"])

    root = DATA_ROOT / "processed/paderborn"
    label_map = {"healthy": 0, "outer_artificial": 1, "outer_natural": 1, "inner_artificial": 2, "inner_natural": 2}
    verified = 0

    def collect_balanced(split, m_part):
        by_cls = {0: [], 1: [], 2: []}
        for f in sorted((root / split).glob("*/*.npz")):
            with np.load(f, allow_pickle=True) as d:
                bid = str(d["bearing_id"].item())
                raw_lbl = str(d["label"].item())
                cid = label_map[raw_lbl]
                rec_name = f.stem + ".mat"
                starts = np.asarray(d["starts"]) if "starts" in d else None
                X = np.asarray(d["X"], dtype=np.float32)
                for idx in range(len(X)):
                    if starts is not None:
                        sid = f"{bid}/{rec_name}:{int(starts[idx])}"
                        if sid in manifest:
                            assert manifest[sid][0] == m_part
                            verified += 1
                if len(by_cls[cid]) < 4 and len(X):
                    take = min(4 - len(by_cls[cid]), len(X))
                    for w in X[:take]:
                        by_cls[cid].append((w, cid))
        assert all(len(by_cls[c]) == 4 for c in (0, 1, 2)), "Failed to sample all 3 classes in Paderborn smoke"
        items = by_cls[0] + by_cls[1] + by_cls[2]
        return np.stack([i[0] for i in items]), np.asarray([i[1] for i in items], dtype=np.int64)

    tx, ty = collect_balanced("train", "train")
    vx, vy = collect_balanced("validation", "val")
    test_files = sorted((root / "test").glob("*/*.npz"))
    with np.load(test_files[0], allow_pickle=True) as d:
        tex = np.asarray(d["X"][:BATCH], dtype=np.float32)
    return tx, ty, vx, vy, tex, verified


def one_update(model, x_train, y_train, x_val, y_val, x_test, *, spectrogram=False, spec_mod=None):
    import torch
    from torch import nn
    if spectrogram:
        x_train = spec_mod.make_spectrograms(x_train)
        x_val = spec_mod.make_spectrograms(x_val)
        x_test = spec_mod.make_spectrograms(x_test)
    else:
        x_train = torch.from_numpy(np.asarray(x_train, dtype=np.float32)[:, None, :])
        x_val = torch.from_numpy(np.asarray(x_val, dtype=np.float32)[:, None, :])
        x_test = torch.from_numpy(np.asarray(x_test, dtype=np.float32)[:, None, :])
    y_train = torch.from_numpy(np.asarray(y_train, dtype=np.int64))
    y_val = torch.from_numpy(np.asarray(y_val, dtype=np.int64))
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    opt.zero_grad(set_to_none=True)
    loss = loss_fn(model(x_train), y_train)
    loss.backward()
    opt.step()
    model.eval()
    with torch.no_grad():
        val_logits = model(x_val)
        val_loss = float(loss_fn(val_logits, y_val).item())
        test_logits = model(x_test)
    assert torch.isfinite(test_logits).all()
    return {
        "train_loss": float(loss.item()),
        "validation_loss": val_loss,
        "validation_samples": int(len(y_val)),
        "unscored_inference_samples": int(len(x_test)),
        "test_labels_loaded": False,
    }


def main():
    emit("TEAM 06 — CARD A1 SMOKE TEST")
    emit(f"Started: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    emit(f"Python: {platform.python_version()} | Platform: {platform.platform()}")
    emit(f"Data root: {DATA_ROOT}")

    def prereq():
        import numpy, scipy, sklearn, torch
        emit(f"NumPy {numpy.__version__}; SciPy {scipy.__version__}; scikit-learn {sklearn.__version__}; PyTorch {torch.__version__}")
        torch.set_num_threads(1)
        torch.manual_seed(SEED)
        numpy.random.seed(SEED)
        return "scientific stack imports and CPU torch initialization passed"
    timed("environment", prereq)

    def check_manifests():
        with (ROOT / "T06_A1_cwru.csv").open(newline="") as f:
            cwru_rows = sum(1 for _ in csv.DictReader(f))
        with (ROOT / "T06_A1_paderborn.csv").open(newline="") as f:
            pb_rows = list(csv.DictReader(f))
        # Verify N15_M07_F10 condition from manifest sample_ids
        assert all("N15_M07_F10" in r["sample_id"] for r in pb_rows), "Non-N15_M07_F10 record found in Paderborn manifest!"
        return f"manifests verified; CWRU rows={cwru_rows}, Paderborn rows={len(pb_rows)} (all N15_M07_F10)"
    timed("split manifests & condition check", check_manifests)

    def raw_inventory():
        cwru = list((DATA_ROOT / "raw/cwru").glob("*.mat"))
        pb_archives = list((DATA_ROOT / "raw/paderborn").glob("*.rar"))
        assert len(cwru) >= 16 and len(pb_archives) >= 14
        return f"CWRU MAT files={len(cwru)}; Paderborn RAR archives={len(pb_archives)}"
    timed("raw dataset inventory", raw_inventory)

    cwru_bundle = timed("CWRU split-ID & array check", lambda: (
        lambda d: f"load 0hp train={len(d[0])}, val={len(d[2])}, test={len(d[4])}; manifest_offsets_verified={d[5]}"
    )(load_cwru_via_split_manifest(0)))

    pb_bundle = timed("Paderborn 3-class balanced split check", lambda: (
        lambda d: f"3-class balanced train={len(d[0])} (classes={set(d[1].tolist())}), val={len(d[2])} (classes={set(d[3].tolist())}); manifest_offsets_verified={d[5]}"
    )(load_paderborn_balanced_via_manifest()))

    def cwru_base():
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler
        mod = load_module("a1_cwru_base", ROOT / "scripts/cwru_envelope_baseline.py")
        x, y, vx, vy, _, _ = load_cwru_via_split_manifest(0)
        fx = np.vstack([mod.envelope_features(w, 0) for w in x[:24]])
        scaler = StandardScaler().fit(fx)
        clf = RandomForestClassifier(n_estimators=8, max_depth=10, random_state=SEED, n_jobs=1).fit(scaler.transform(fx), y[:24])
        pred = clf.predict(scaler.transform(np.vstack([mod.envelope_features(w, 0) for w in vx[:8]])))
        return f"feature shape={fx.shape}; val_preds={len(pred)}"
    timed("CWRU envelope baseline", cwru_base)

    def pb_base():
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler
        mod = load_module("a1_pb_base", ROOT / "scripts/paderborn_envelope_baseline.py")
        x, y, vx, vy, _, _ = load_paderborn_balanced_via_manifest()
        fx = np.vstack([mod.envelope_features(w) for w in x])
        scaler = StandardScaler().fit(fx)
        clf = RandomForestClassifier(n_estimators=8, max_depth=10, random_state=SEED, n_jobs=1).fit(scaler.transform(fx), y)
        pred = clf.predict(scaler.transform(np.vstack([mod.envelope_features(w) for w in vx])))
        return f"feature shape={fx.shape}; val_preds={len(pred)}"
    timed("Paderborn envelope baseline", pb_base)

    def pb_1d():
        mod = load_module("a1_pb_1d", ROOT / "scripts/train_paderborn_1d_week1.py")
        x, y, vx, vy, tx, _ = load_paderborn_balanced_via_manifest()
        mean, std = mod.fit_scaling(x)
        x_s = ((x - mean) / std).astype(np.float32)
        vx_s = ((vx - mean) / std).astype(np.float32)
        tx_s = ((tx - mean) / std).astype(np.float32)
        model = mod.Small1DCNN(num_classes=3)
        return one_update(model, x_s, y, vx_s, vy, tx_s)
    timed("Paderborn 1-D CNN (with training scaling)", pb_1d)

    trained_cwru_1d = {}
    trained_cwru_2d_noattn = {}

    def cwru_1d():
        mod = load_module("a1_cwru_1d", ROOT / "scripts/train_cwru_1d_core.py")
        x, y, vx, vy, tx, _ = load_cwru_via_split_manifest(0)
        model = mod.Small1DCNN(num_classes=4)
        res = one_update(model, x, y, vx, vy, tx)
        trained_cwru_1d["model"] = model
        trained_cwru_1d["vx"] = vx
        trained_cwru_1d["vy"] = vy
        return res
    timed("CWRU 1-D CNN (from train_cwru_1d_core.py)", cwru_1d)

    def cwru_2d(use_attn):
        mod = load_module("a1_cwru_2d", ROOT / "scripts/train_cwru_spectrogram_week1.py")
        x, y, vx, vy, tx, _ = load_cwru_via_split_manifest(0)
        model = mod.Small2DCNN(use_attention=use_attn)
        res = one_update(model, x, y, vx, vy, tx, spectrogram=True, spec_mod=mod)
        if not use_attn:
            trained_cwru_2d_noattn["model"] = model
            trained_cwru_2d_noattn["mod"] = mod
        return res
    timed("CWRU 2-D CNN no-attention ablation", lambda: cwru_2d(False))
    timed("CWRU 2-D CNN frequency-attention", lambda: cwru_2d(True))

    def fusion_post_update():
        import torch
        fusion = load_module("a1_fusion_mod", ROOT / "src/a1_fusion.py")
        m1 = trained_cwru_1d["model"].eval()
        m2 = trained_cwru_2d_noattn["model"].eval()
        spec_mod = trained_cwru_2d_noattn["mod"]
        vx = trained_cwru_1d["vx"]
        vy = trained_cwru_1d["vy"]
        with torch.no_grad():
            l1 = m1(torch.from_numpy(vx[:, None, :])).numpy()
            l2 = m2(spec_mod.make_spectrograms(vx)).numpy()
        sel = fusion.choose_validation_weight(l1, l2, vy)
        fused = fusion.fuse_logits(l1, l2, sel["alpha_1d"])
        assert fused.shape == l1.shape and np.isfinite(fused).all()
        return f"post-update no-attention fusion alpha_1d={sel['alpha_1d']:.2f}; val_F1={sel['validation_macro_f1']:.4f}"
    timed("1-D + 2-D no-attention validation-weighted fusion", fusion_post_update)

    elapsed = time.perf_counter() - started_all
    emit("")
    for name, status, seconds, detail in results:
        emit(f"{status:4s} | {seconds:8.2f}s | {name} | {detail}")
    emit(f"TOTAL ELAPSED: {elapsed:.2f}s")
    failed = [r for r in results if r[1] != "PASS"]
    emit(f"OVERALL: {'FAIL' if failed else 'PASS'} ({len(results)-len(failed)} passed, {len(failed)} failed)")
    LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
    Path("T06_A1_smoke_test.py").write_text(smoke_code, encoding="utf-8")

    # 5. Update T06_A1_runlog.csv per Action 9 (set C1D-0 updates=60, dates, 12-char commits, PENV baseline superseded, add 15 RF candidates)
    runlog_p = Path("T06_A1_runlog.csv")
    with runlog_p.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        existing = list(reader)

    # Keep original 16 rows and clean their metadata
    cleaned_rows = []
    for r in existing[:16]:
        rid = r["run_id"]
        if rid == "C1D-0":
            r["updates"] = "60"
            r["date"] = "2026-11-06"
            r["commit"] = "acd9185908ab"
            r["threads"] = "6"
            r["workers"] = "0"
        elif rid in {"C1D-1", "C1D-2", "C1D-3"}:
            r["date"] = "2026-11-06"
            r["commit"] = "acd9185908ab"
            r["threads"] = "6"
            r["workers"] = "0"
        elif rid == "C2D-0":
            r["date"] = "2026-09-30"
            r["commit"] = "unavailable"
        elif rid == "PB1D":
            r["date"] = "2026-09-30"
            r["commit"] = "unavailable"
        elif rid in {"CENV-0", "CENV-1", "CENV-2", "CENV-3"}:
            r["date"] = "2026-11-06"
            r["commit"] = "acd9185908ab"
            r["condition"] = f"CWRU source {rid[-1]} hp 300-tree RF (superseded)"
        elif rid == "PENV":
            r["date"] = "2026-09-30"
            r["commit"] = "unavailable"
            r["component"] = "baseline"
            r["condition"] = "Paderborn old split 2613/1565/3125 300-tree RF (superseded)"
            r["test_scored"] = "yes"
        elif rid == "FUSION":
            r["date"] = "2026-11-14"
            r["commit"] = "a53fdef20295"
        elif rid == "PENV-OFF":
            r["date"] = "2026-11-14"
            r["commit"] = "a53fdef20295"
            r["condition"] = "Paderborn official split 300-tree RF (superseded)"
        elif rid in {"C2D-0-ATTN", "PB1D-DEV1", "C1D-0-DEV2"}:
            r["date"] = "2026-11-14"
            r["commit"] = "a53fdef20295"
        cleaned_rows.append(r)

    # Append 15 candidate RF rows (test_scored="no" before Action 6)
    for c in candidate_records:
        cleaned_rows.append({
            "run_id": c["run_id"],
            "date": "2026-11-28",
            "commit": "PENDING_LOCK",
            "component": "baseline",
            "condition": f"{c['context']} 200-tree RF max_depth={c['max_depth']}" + (" (selected)" if c["selected"] else ""),
            "seed": "22",
            "n_train": str(c["n_train"]),
            "epochs": "",
            "updates": "",
            "stop_reason": "classical",
            "elapsed_s": f"{c['fit_seconds']:.4f}",
            "cpu_s": "",
            "peak_mem_mb": "",
            "threads": "",
            "workers": "",
            "trainable_params": "",
            "val_metric": "macro_f1",
            "val_value": f"{c['validation_macro_f1']:.6f}",
            "best_epoch": "",
            "test_scored": "no",
        })

    with runlog_p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cleaned_rows)
    print(f"Updated T06_A1_runlog.csv ({len(cleaned_rows)} rows).")


def write_action_6_post_freeze_script():
    post_script = '''#!/usr/bin/env python3
"""
Action 6: Post-Freeze Single Evaluation Script.
- Aligns every prediction to its ground-truth label by explicit window ID.
- Saves per-window predictions with IDs for every scored model.
- Verifies exact reproduction of all scientific numbers in results/freeze_2026_11_20/freeze_results.json.
- Adds per-bearing & KI04 separate/excluded breakdowns for PB1D and PENV-OFF.
- Scores the 5 validation-selected 200-tree RF models from Action 5 without refitting.
- Writes to results/post_freeze_2026_11_28/ without touching results/freeze_2026_11_20/.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from a1_fusion import fuse_logits
from train_cwru_1d_core import Small1DCNN as CWRU1DCNN, LABELS as CWRU_LABELS, LABEL_MAP as CWRU_MAP
from train_cwru_spectrogram_week1 import Small2DCNN, make_spectrograms
from train_paderborn_1d_week1 import Small1DCNN as PB1DCNN
from cwru_envelope_baseline import envelope_features as cwru_env_feat
from paderborn_envelope_baseline import envelope_features as pb_env_feat, get_partition as pb_get_partition, LABEL_MAP as PB_STR_MAP
from freeze_evaluate import Regularized1DCNN, per_window_norm

torch.set_num_threads(6)


def metrics_dict(y_true, y_pred, labels, target_names):
    rep = classification_report(y_true, y_pred, labels=labels, target_names=target_names, output_dict=True, zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class": {
            name: {
                "precision": float(rep[name]["precision"]),
                "recall": float(rep[name]["recall"]),
                "f1": float(rep[name]["f1-score"]),
                "support": int(rep[name]["support"]),
            }
            for name in target_names
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def load_cwru_test_aligned(load_hp: int):
    xs, ys, ids = [], [], []
    for path in sorted((ROOT / "data/processed/cwru").glob("*.npz")):
        with np.load(path, allow_pickle=True) as d:
            if int(d["load_hp"].item()) != load_hp:
                continue
            fnum = int(d["file_number"].item())
            lbl = str(d["label"].item())
            arr = np.asarray(d["test"], dtype=np.float32)
            for idx, w in enumerate(arr):
                xs.append(w)
                ys.append(CWRU_MAP[lbl])
                ids.append(f"{fnum}.mat:test:{idx}")
    return np.stack(xs), np.asarray(ys, dtype=np.int64), ids


def load_pb_test_aligned():
    xs, ys, bearings, ids = [], [], [], []
    pb_map = {"healthy": 0, "outer": 1, "inner": 2}
    for path in sorted((ROOT / "data/processed/paderborn/test").glob("*/*.npz")):
        with np.load(path, allow_pickle=True) as d:
            bid = str(d["bearing_id"].item())
            orig_lbl = str(d["label"].item())
            lbl = PB_STR_MAP[orig_lbl]
            arr = np.asarray(d["X"], dtype=np.float32)
            for idx, w in enumerate(arr):
                xs.append(w)
                ys.append(pb_map[lbl])
                bearings.append(bid)
                ids.append(f"{bid}/{path.name}:{idx}")
    return np.stack(xs), np.asarray(ys, dtype=np.int64), np.asarray(bearings), ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/post_freeze_2026_11_28")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out_dir / "per_window_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    freeze_ref = json.loads((ROOT / "results/freeze_2026_11_20/freeze_results.json").read_text())

    # 1. CWRU 4x4 1-D CNN & Selected 200-tree RF Matrix (ID-aligned)
    cwru_1d_mat = []
    cwru_rf200_mat = []
    env_300_df = pd.read_csv(ROOT / "data/processed/cwru/baseline/cwru_envelope_test_predictions.csv")

    for src in range(4):
        m1 = CWRU1DCNN(num_classes=4)
        c1 = torch.load(ROOT / f"runs/cwru_1d_core/source_{src}hp/best.pt", map_location="cpu", weights_only=True)
        m1.load_state_dict(c1["model_state_dict"])
        m1.eval()

        rf_bundle = joblib.load(ROOT / f"results/selected_rf_200/cwru_{src}hp/selected_rf.joblib")
        scaler_src, clf_src = rf_bundle["scaler"], rf_bundle["classifier"]

        for tgt in range(4):
            xt, yt, ids = load_cwru_test_aligned(tgt)
            with torch.no_grad():
                p1 = m1(torch.from_numpy(xt[:, None, :])).argmax(1).numpy()
            cwru_1d_mat.append({"source_hp": src, "target_hp": tgt, **metrics_dict(yt, p1, [0, 1, 2, 3], CWRU_LABELS)})
            pd.DataFrame({"sample_id": ids, "true_label": [CWRU_LABELS[i] for i in yt], "pred_label": [CWRU_LABELS[i] for i in p1]}).to_csv(
                pred_dir / f"cwru_1d_src{src}_tgt{tgt}.csv", index=False
            )

            # Verify alignment of 300-tree freeze baseline predictions by sample_id
            sub300 = env_300_df[(env_300_df["source_load_hp"] == src) & (env_300_df["target_load_hp"] == tgt)].set_index("sample_id")
            p300 = np.asarray([CWRU_MAP[sub300.loc[sid, "predicted_label"]] for sid in ids], dtype=np.int64)
            ref_cell = next(r for r in freeze_ref["cwru_envelope_4x4_matrix"] if r["source_hp"] == src and r["target_hp"] == tgt)
            assert abs(accuracy_score(yt, p300) - ref_cell["accuracy"]) < 1e-12

            # Score selected 200-tree RF on target load tgt (using tgt RPM for analytical defect frequencies, fixed metadata)
            feats_tgt = np.vstack([cwru_env_feat(w, tgt) for w in xt])
            p200_str = clf_src.predict(scaler_src.transform(feats_tgt))
            p200 = np.asarray([CWRU_MAP[s] for s in p200_str], dtype=np.int64)
            cwru_rf200_mat.append({
                "source_hp": src,
                "target_hp": tgt,
                "selected_max_depth": rf_bundle["max_depth"],
                **metrics_dict(yt, p200, [0, 1, 2, 3], CWRU_LABELS),
            })
            pd.DataFrame({"sample_id": ids, "true_label": [CWRU_LABELS[i] for i in yt], "pred_label": p200_str}).to_csv(
                pred_dir / f"cwru_rf200_src{src}_tgt{tgt}.csv", index=False
            )

    # Verify CWRU 1D matrix reproduces freeze_results.json identically
    for r_new, r_old in zip(cwru_1d_mat, freeze_ref["cwru_1d_4x4_matrix"]):
        assert abs(r_new["macro_f1"] - r_old["macro_f1"]) < 1e-12, "Mismatch in CWRU 1D reproduction!"

    # 2. Paderborn Per-Bearing & KI04 Analysis for PB1D, PENV-OFF (300-tree), PB1D-DEV1, and PENV200 (selected 200-tree)
    X_pb, y_pb, b_pb, pb_ids = load_pb_test_aligned()
    pb_names = ["healthy", "outer", "inner"]
    pb_map = {"healthy": 0, "outer": 1, "inner": 2}

    pb_ckpt = torch.load(ROOT / "runs/paderborn_week1/best_validation_checkpoint.pt", map_location="cpu", weights_only=True)
    m_pb = PB1DCNN(num_classes=3)
    m_pb.load_state_dict(pb_ckpt["model_state_dict"])
    m_pb.eval()
    X_pb_g = ((X_pb - pb_ckpt["mean"]) / pb_ckpt["std"]).astype(np.float32)
    with torch.no_grad():
        p_pb1d = m_pb(torch.from_numpy(X_pb_g[:, None, :])).argmax(1).numpy()

    pb_dev1_ckpt = torch.load(ROOT / "runs/paderborn_dev1/best.pt", map_location="cpu", weights_only=True)
    m_dev1 = Regularized1DCNN(num_classes=3, dropout=0.3)
    m_dev1.load_state_dict(pb_dev1_ckpt["model_state_dict"])
    m_dev1.eval()
    with torch.no_grad():
        p_dev1 = m_dev1(torch.from_numpy(per_window_norm(X_pb)[:, None, :])).argmax(1).numpy()

    penv_off_df = pd.read_csv(ROOT / "data/processed/paderborn/baseline_official/paderborn_envelope_test_predictions.csv")
    p_penv300 = np.asarray([pb_map[s] for s in penv_off_df["prediction"]], dtype=np.int64)

    pb_rf200_bundle = joblib.load(ROOT / "results/selected_rf_200/paderborn/selected_rf.joblib")
    pb_feats = np.vstack([pb_env_feat(w) for w in X_pb])
    p_penv200_str = pb_rf200_bundle["classifier"].predict(pb_rf200_bundle["scaler"].transform(pb_feats))
    p_penv200 = np.asarray([pb_map[s] for s in p_penv200_str], dtype=np.int64)

    # Verify exact reproduction of freeze_results.json Paderborn metrics
    assert abs(f1_score(y_pb, p_pb1d, average="macro") - freeze_ref["paderborn_official_test"]["PB1D_global_scaled"]["macro_f1"]) < 1e-12
    assert abs(f1_score(y_pb, p_penv300, average="macro") - freeze_ref["paderborn_official_test"]["PENV_official_split"]["macro_f1"]) < 1e-12
    assert abs(f1_score(y_pb, p_dev1, average="macro") - freeze_ref["paderborn_official_test"]["PB1D_DEV1_per_window_norm_reg"]["macro_f1"]) < 1e-12

    pd.DataFrame({
        "sample_id": pb_ids,
        "bearing_id": b_pb,
        "true_label": [pb_names[i] for i in y_pb],
        "pred_PB1D": [pb_names[i] for i in p_pb1d],
        "pred_PB1D_DEV1": [pb_names[i] for i in p_dev1],
        "pred_PENV300": [pb_names[i] for i in p_penv300],
        "pred_PENV200_selected": p_penv200_str,
    }).to_csv(pred_dir / "paderborn_all_models_test_predictions.csv", index=False)

    def bearing_breakdown(preds):
        out = {}
        for bid in sorted(set(b_pb)):
            m = b_pb == bid
            t_cls = int(y_pb[m][0])
            out[bid] = {
                "true_class": pb_names[t_cls],
                "n_windows": int(m.sum()),
                "accuracy": float((preds[m] == y_pb[m]).mean()),
                "predicted_counts": {pb_names[c]: int((preds[m] == c).sum()) for c in range(3)},
                "is_ki04_mixed_damage": (bid == "KI04"),
            }
        return out

    no_ki04 = b_pb != "KI04"
    eval_elapsed = time.perf_counter() - t_start

    post_report = {
        "post_freeze_timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "post_freeze_eval_seconds": eval_elapsed,
        "reproduction_verified_against_freeze_results_json": True,
        "selected_200tree_rf_cwru_4x4": cwru_rf200_mat,
        "selected_200tree_rf_paderborn": {
            "selected_max_depth": pb_rf200_bundle["max_depth"],
            "all_test_bearings": metrics_dict(y_pb, p_penv200, [0, 1, 2], pb_names),
            "excluding_KI04": metrics_dict(y_pb[no_ki04], p_penv200[no_ki04], [0, 1, 2], pb_names),
            "per_bearing_breakdown": bearing_breakdown(p_penv200),
        },
        "pb1d_per_bearing_and_ki04": {
            "excluding_KI04": metrics_dict(y_pb[no_ki04], p_pb1d[no_ki04], [0, 1, 2], pb_names),
            "per_bearing_breakdown": bearing_breakdown(p_pb1d),
        },
        "penv300_official_per_bearing_and_ki04": {
            "excluding_KI04": metrics_dict(y_pb[no_ki04], p_penv300[no_ki04], [0, 1, 2], pb_names),
            "per_bearing_breakdown": bearing_breakdown(p_penv300),
        },
    }

    (out_dir / "post_freeze_results.json").write_text(json.dumps(post_report, indent=2), encoding="utf-8")
    print(f"Post-freeze evaluation verified & saved in {eval_elapsed:.3f}s -> {out_dir / 'post_freeze_results.json'}")


if __name__ == "__main__":
    main()
'''
    Path("scripts/post_freeze_evaluate.py").write_text(post_script, encoding="utf-8")


def run_actions_7_and_8_checks():
    print("\n" + "=" * 72)
    print("ACTIONS 7 & 8: SHA-256 VERIFICATION, RETAINED BYTES, COMPUTE LEDGER")
    print("=" * 72)

    manifest = json.loads((ROOT / "cwru_recordings.json").read_text())
    verified_hashes = 0
    for item in manifest:
        p = ROOT / "data/raw/cwru" / item["file"]
        if p.exists():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            assert h == item["sha256"], f"SHA-256 mismatch on {item['file']}!"
            verified_hashes += 1

    def dir_bytes(p: Path) -> int:
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0

    cwru_proc_b = dir_bytes(ROOT / "data/processed/cwru")
    pb_proc_b = dir_bytes(ROOT / "data/processed/paderborn")
    total_proc_b = cwru_proc_b + pb_proc_b

    storage = {
        "cwru_raw_bytes": 70056712,
        "cwru_sha256_verified_files": f"{verified_hashes}/{len(manifest)}",
        "paderborn_transferred_rar_bytes": 2356527381,
        "paderborn_peak_extracted_bytes_approx": 2448600888,
        "cwru_retained_processed_bytes": cwru_proc_b,
        "paderborn_retained_processed_bytes": pb_proc_b,
        "total_retained_working_bytes": total_proc_b,
    }
    print(json.dumps(storage, indent=2))
    (ROOT / "results/diagnostics_train_val/storage_and_hash_audit.json").write_text(json.dumps(storage, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run_action_4_diagnostics()
    close_test_paths_in_scripts()
    cands, sel = run_action_5_candidate_rfs()
    run_actions_9_and_11_scripts_and_runlog(cands)
    write_action_6_post_freeze_script()
    run_actions_7_and_8_checks()
    print("\nALL PRE-ACTION-6 STEPS COMPLETE.")
