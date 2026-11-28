#!/usr/bin/env python3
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
