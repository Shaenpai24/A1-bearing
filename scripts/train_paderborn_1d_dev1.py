#!/usr/bin/env python3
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
