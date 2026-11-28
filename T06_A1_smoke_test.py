#!/usr/bin/env python3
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
    by_file_part = {}
    with (ROOT / "T06_A1_cwru.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["partition"] == "excluded":
                continue
            fprefix = row["sample_id"].split(":")[0]
            by_file_part.setdefault((fprefix, row["partition"]), []).append((row["sample_id"], row["label"]))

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
                expected_rows = by_file_part.get((f"{fnum}.mat", m_part), [])
                assert len(arr) == len(expected_rows), f"Count mismatch on {fnum}.mat {m_part}: {len(arr)} vs {len(expected_rows)}"
                for sid, mlbl in expected_rows:
                    assert mlbl == lbl, f"Label mismatch on {sid}: {mlbl} vs {lbl}"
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
    by_rec = {}
    with (ROOT / "T06_A1_paderborn.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rec_key = row["sample_id"].split(":")[0]
            by_rec.setdefault(rec_key, []).append((row["sample_id"], row["partition"], row["label"]))

    root = DATA_ROOT / "processed/paderborn"
    label_map = {"healthy": 0, "outer_artificial": 1, "outer_natural": 1, "inner_artificial": 2, "inner_natural": 2}
    verified = 0

    def collect_balanced(split, m_part):
        nonlocal verified
        by_cls = {0: [], 1: [], 2: []}
        for f in sorted((root / split).glob("*/*.npz")):
            with np.load(f, allow_pickle=True) as d:
                bid = str(d["bearing_id"].item())
                raw_lbl = str(d["label"].item())
                cid = label_map[raw_lbl]
                rec_key = f"{bid}/{f.stem}.mat"
                X = np.asarray(d["X"], dtype=np.float32)
                expected_rows = by_rec.get(rec_key, [])
                assert len(X) == len(expected_rows), f"Count mismatch on {rec_key}: {len(X)} vs {len(expected_rows)}"
                for sid, spart, _ in expected_rows:
                    assert spart == m_part, f"Partition mismatch on {sid}: {spart} vs {m_part}"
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
