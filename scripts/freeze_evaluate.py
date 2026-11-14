#!/usr/bin/env python3
"""
Team 06 / Card A1 — Final Results-Freeze Evaluation Script.

DO NOT RUN BEFORE THE RESULTS FREEZE (20 November 2026, 23:59 IST)
unless explicitly executing the single final test evaluation.
Requires --confirm-freeze to touch held-out test labels.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from a1_fusion import fuse_logits
from train_cwru_1d_core import Small1DCNN as CWRU1DCNN, LABELS as CWRU_LABELS, LABEL_MAP as CWRU_MAP
from train_cwru_spectrogram_week1 import Small2DCNN, make_spectrograms
from train_paderborn_1d_week1 import Small1DCNN as PB1DCNN, load_split as load_pb_split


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
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x).squeeze(-1))


def per_window_norm(X: np.ndarray) -> np.ndarray:
    mean = X.mean(axis=1, keepdims=True)
    std = np.maximum(X.std(axis=1, keepdims=True), 1e-6)
    return ((X - mean) / std).astype(np.float32)


def load_cwru_test_by_load(load_hp: int):
    xs, ys = [], []
    for path in sorted((ROOT / "data/processed/cwru").glob("*.npz")):
        with np.load(path, allow_pickle=True) as d:
            if int(d["load_hp"].item()) != load_hp:
                continue
            label = str(d["label"].item())
            x = np.asarray(d["test"], dtype=np.float32)
            if len(x):
                xs.append(x)
                ys.extend([CWRU_MAP[label]] * len(x))
    return np.concatenate(xs, axis=0), np.asarray(ys, dtype=np.int64)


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-freeze", action="store_true", required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/freeze_2026_11_20")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)

    # 1. CWRU 4x4 Cross-Load Matrix (1-D CNN + Envelope Baseline)
    cwru_1d_matrix = []
    for src in range(4):
        m = CWRU1DCNN(num_classes=4)
        ckpt = torch.load(ROOT / f"runs/cwru_1d_core/source_{src}hp/best.pt", map_location="cpu", weights_only=True)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        for tgt in range(4):
            xt, yt = load_cwru_test_by_load(tgt)
            with torch.no_grad():
                preds = m(torch.from_numpy(xt[:, None, :])).argmax(1).numpy()
            res = metrics_dict(yt, preds, [0, 1, 2, 3], CWRU_LABELS)
            res["source_hp"] = src
            res["target_hp"] = tgt
            cwru_1d_matrix.append(res)

    # Also evaluate C1D-0-DEV2 (per-window normalized 0 hp) across all 4 target loads
    m_dev2 = CWRU1DCNN(num_classes=4)
    ckpt_dev2 = torch.load(ROOT / "runs/cwru_1d_dev2/best.pt", map_location="cpu", weights_only=True)
    m_dev2.load_state_dict(ckpt_dev2["model_state_dict"])
    m_dev2.eval()
    cwru_1d_dev2_row = []
    for tgt in range(4):
        xt, yt = load_cwru_test_by_load(tgt)
        with torch.no_grad():
            preds = m_dev2(torch.from_numpy(per_window_norm(xt)[:, None, :])).argmax(1).numpy()
        res = metrics_dict(yt, preds, [0, 1, 2, 3], CWRU_LABELS)
        res["source_hp"] = 0
        res["target_hp"] = tgt
        cwru_1d_dev2_row.append(res)

    # Score saved CWRU envelope baseline test predictions
    env_preds_df = pd.read_csv(ROOT / "data/processed/cwru/baseline/cwru_envelope_test_predictions.csv")
    cwru_env_matrix = []
    for src in range(4):
        for tgt in range(4):
            _, yt = load_cwru_test_by_load(tgt)
            sub = env_preds_df[(env_preds_df["source_load_hp"] == src) & (env_preds_df["target_load_hp"] == tgt)]
            yp = np.asarray([CWRU_MAP[lbl] for lbl in sub["predicted_label"]], dtype=np.int64)
            res = metrics_dict(yt, yp, [0, 1, 2, 3], CWRU_LABELS)
            res["source_hp"] = src
            res["target_hp"] = tgt
            cwru_env_matrix.append(res)

    # 2. CWRU 0-hp Reference Models (2-D No-Attn, 2-D Freq-Attn, Validation-Weighted Fusion)
    xt0, yt0 = load_cwru_test_by_load(0)
    m2_noattn = Small2DCNN(use_attention=False)
    c2_no = torch.load(ROOT / "runs/cwru_spectrogram_week1/best_validation_checkpoint.pt", map_location="cpu", weights_only=True)
    m2_noattn.load_state_dict(c2_no["model_state_dict"] if "model_state_dict" in c2_no else c2_no)
    m2_noattn.eval()

    m2_attn = Small2DCNN(use_attention=True)
    c2_at = torch.load(ROOT / "runs/cwru_spectrogram_attn/best_validation_checkpoint.pt", map_location="cpu", weights_only=True)
    m2_attn.load_state_dict(c2_at["model_state_dict"] if "model_state_dict" in c2_at else c2_at)
    m2_attn.eval()

    m1_0 = CWRU1DCNN(num_classes=4)
    c1_0 = torch.load(ROOT / "runs/cwru_1d_core/source_0hp/best.pt", map_location="cpu", weights_only=True)
    m1_0.load_state_dict(c1_0["model_state_dict"])
    m1_0.eval()

    fusion_cfg = json.loads((ROOT / "runs/cwru_fusion_val/fusion_validation_report.json").read_text())
    alpha_1d = float(fusion_cfg["alpha_1d"])

    with torch.no_grad():
        l1_test = m1_0(torch.from_numpy(xt0[:, None, :])).numpy()
        sx0 = make_spectrograms(xt0)
        l2_no_test = m2_noattn(sx0).numpy()
        l2_at_test = m2_attn(sx0).numpy()

    fused_probs = fuse_logits(l1_test, l2_no_test, alpha_1d)
    cwru_0hp_ref = {
        "C2D-0_no_attention": metrics_dict(yt0, np.argmax(l2_no_test, axis=1), [0, 1, 2, 3], CWRU_LABELS),
        "C2D-0-ATTN_freq_attention": metrics_dict(yt0, np.argmax(l2_at_test, axis=1), [0, 1, 2, 3], CWRU_LABELS),
        "FUSION_1d_plus_2d_noattn": {
            "alpha_1d": alpha_1d,
            **metrics_dict(yt0, np.argmax(fused_probs, axis=1), [0, 1, 2, 3], CWRU_LABELS),
        },
    }

    # 3. Paderborn Artificial-to-Natural Transfer + Per-Bearing (KI04) Analysis
    pb_root = ROOT / "data/processed/paderborn"
    X_pb_te, y_pb_te, bearings_pb_te, _ = load_pb_split(pb_root, "test")
    pb_labels = ["healthy", "outer", "inner"]

    # PB1D (original global-scaled)
    pb_ckpt = torch.load(ROOT / "runs/paderborn_week1/best_validation_checkpoint.pt", map_location="cpu", weights_only=True)
    m_pb = PB1DCNN(num_classes=3)
    m_pb.load_state_dict(pb_ckpt["model_state_dict"])
    m_pb.eval()
    X_pb_te_global = ((X_pb_te - pb_ckpt["mean"]) / pb_ckpt["std"]).astype(np.float32)
    with torch.no_grad():
        preds_pb = m_pb(torch.from_numpy(X_pb_te_global[:, None, :])).argmax(1).numpy()

    # PB1D-DEV1 (per-window normalized + BN + Dropout)
    pb_dev1_ckpt = torch.load(ROOT / "runs/paderborn_dev1/best.pt", map_location="cpu", weights_only=True)
    m_pb_dev1 = Regularized1DCNN(num_classes=3, dropout=0.3)
    m_pb_dev1.load_state_dict(pb_dev1_ckpt["model_state_dict"])
    m_pb_dev1.eval()
    with torch.no_grad():
        preds_pb_dev1 = m_pb_dev1(torch.from_numpy(per_window_norm(X_pb_te)[:, None, :])).argmax(1).numpy()

    # PENV-OFF (official split predictions)
    penv_df = pd.read_csv(ROOT / "data/processed/paderborn/baseline_official/paderborn_envelope_test_predictions.csv")
    pb_map = {"healthy": 0, "outer": 1, "inner": 2}
    preds_penv = np.asarray([pb_map[lbl] for lbl in penv_df["prediction"]], dtype=np.int64)

    bearings_arr = np.asarray(bearings_pb_te)
    per_bearing_dev1 = {}
    for b_id in sorted(set(bearings_pb_te)):
        mask = bearings_arr == b_id
        true_cls = int(y_pb_te[mask][0])
        per_bearing_dev1[b_id] = {
            "true_class": pb_labels[true_cls],
            "n_windows": int(mask.sum()),
            "accuracy": float((preds_pb_dev1[mask] == y_pb_te[mask]).mean()),
            "predicted_counts": {
                pb_labels[c]: int((preds_pb_dev1[mask] == c).sum()) for c in range(3)
            },
            "is_ki04_mixed_damage_caveat": (b_id == "KI04"),
        }

    # Historical PENV disclosure
    penv_hist = json.loads((ROOT / "data/processed/paderborn/baseline/paderborn_envelope_baseline.json").read_text())

    freeze_report = {
        "freeze_timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "cwru_1d_4x4_matrix": cwru_1d_matrix,
        "cwru_1d_dev2_0hp_row": cwru_1d_dev2_row,
        "cwru_envelope_4x4_matrix": cwru_env_matrix,
        "cwru_0hp_reference_and_ablation": cwru_0hp_ref,
        "paderborn_official_test": {
            "PENV_official_split": metrics_dict(y_pb_te, preds_penv, [0, 1, 2], pb_labels),
            "PB1D_global_scaled": metrics_dict(y_pb_te, preds_pb, [0, 1, 2], pb_labels),
            "PB1D_DEV1_per_window_norm_reg": metrics_dict(y_pb_te, preds_pb_dev1, [0, 1, 2], pb_labels),
            "PB1D_DEV1_per_bearing_breakdown": per_bearing_dev1,
            "PB1D_DEV1_excluding_KI04": metrics_dict(
                y_pb_te[bearings_arr != "KI04"],
                preds_pb_dev1[bearings_arr != "KI04"],
                [0, 1, 2],
                pb_labels,
            ),
        },
        "historical_disclosure_PENV_old_split": {
            "note": "Evaluated prior to results freeze on older 2613/1565/3125 split (test_scored=true); preserved verbatim for mandatory disclosure.",
            "validation": penv_hist.get("validation"),
            "test": penv_hist.get("test"),
        },
    }

    (out_dir / "freeze_results.json").write_text(json.dumps(freeze_report, indent=2), encoding="utf-8")
    print(f"Freeze evaluation complete -> {out_dir / 'freeze_results.json'}")


if __name__ == "__main__":
    main()
