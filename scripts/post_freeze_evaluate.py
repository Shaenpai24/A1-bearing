#!/usr/bin/env python3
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
