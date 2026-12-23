#!/usr/bin/env python3
"""
Quantisation benchmark - Non-quantised vs FP32 vs FP16 vs INT8, at EVERY damage level.
Runs identically on the PC (notebook section 28.1) and on the NVIDIA Jetson,
on the same frozen test set (test_package/: PTB-XL fold 10 with the exact masks
used by the notebook for 0-11 missing leads).

Models compared (all in this folder):
    Non-quantised  ecg_deploy.pt   the model as trained
    FP32           ecg_fp32.pt     exported 32-bit model
    FP16           ecg_fp16.pt     exported 16-bit model
    INT8           ecg_int8.pt     exported 8-bit quantised model (CPU)
Metrics: macro AUROC and macro F1 at each damage level, time to run the whole
test, time per recording, size on disk.
Results -> quantisation_results_<device>.csv

Usage (inside the jetson/ folder)
    python3 quant_benchmark.py                   # full test set, all models
    python3 quant_benchmark.py --limit 200       # quicker: first 200 recordings
Needs: torch (NVIDIA JetPack build on the Jetson), numpy, pandas, scikit-learn.
"""
import argparse
import importlib.util
import os
import platform
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore", message=".*torch.ao.quantization is deprecated.*")
HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("jetson_infer", os.path.join(HERE, "jetson_infer.py"))
ji = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ji)

MODEL_FILES = {"Non-quantised": "ecg_deploy.pt", "FP32": ji.EXPORT_FILES["fp32"],
               "FP16": ji.EXPORT_FILES["fp16"], "INT8": ji.EXPORT_FILES["int8"]}


def device_info():
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    return {"machine": platform.machine(), "gpu": gpu, "torch": torch.__version__}


def auroc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def macro_f1(Y, P, thr):
    pr = P >= thr[None]
    f1 = []
    for j in range(Y.shape[1]):
        tp = (pr[:, j] & (Y[:, j] > .5)).sum()
        fp = (pr[:, j] & (Y[:, j] < .5)).sum()
        fn = (~pr[:, j] & (Y[:, j] > .5)).sum()
        f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f1))


def load_package(folder):
    meta = np.load(os.path.join(folder, "test_meta.npz"), allow_pickle=False)
    x = np.load(os.path.join(folder, "test_x.npy"), mmap_mode="r")
    return x, {k: meta[k] for k in meta.files}


def load_file_models(folder=HERE, names=None):
    """{name: (unet, clf, device, size_mb)} from the model files in `folder`."""
    out = {}
    for name, f in MODEL_FILES.items():
        if names and name not in names:
            continue
        path = os.path.join(folder, f)
        if not os.path.exists(path):
            print(f"  {name:<14} missing ({f}) - skipped")
            continue
        try:
            if name == "Non-quantised":
                b = ji.load_bundle(path)
                u, c = ji._fp32_models(b)
                d = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                u, c = u.to(d), c.to(d)
            else:
                u, c, d, _ = ji.load_exported(path)
            out[name] = (u, c, d, os.path.getsize(path) / 2 ** 20)
        except Exception as e:                                  # e.g. FP16 without a GPU
            print(f"  {name:<14} UNAVAILABLE here: {type(e).__name__}: {str(e)[:100]}")
    return out


def _sync(d):
    if d.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def _forward(u, c, d, x, mask, dec):
    dt = torch.float16 if next(u.parameters(), torch.empty(0)).dtype == torch.float16 else torch.float32
    xd, mk = x.to(d, dt), mask.to(d, dt)
    m3 = mk.unsqueeze(-1)
    sp = xd * (1 - m3) + u(torch.cat([xd * (1 - m3), m3.expand_as(xd)], dim=1)) * m3
    cin = sp if dec <= 1 else F.avg_pool1d(sp, dec, dec)
    return torch.sigmoid(c(cin).float()).cpu().numpy()


def evaluate(models, folder=HERE, limit=None, batch_size=32, n_timing=50, device_name=None,
             verbose=True):
    """models: {name: (unet, clf, device, size_mb)}. Returns a results DataFrame
    (one row per model and damage level) and writes quantisation_results_<device>.csv."""
    import pandas as pd
    say = print if verbose else (lambda *a, **k: None)
    meta_b = ji.load_bundle(os.path.join(folder, "ecg_deploy.pt"))
    thr = np.asarray(meta_b["thresholds"], dtype=float)
    dec = int(meta_b["clf_decimate"])
    x_all, meta = load_package(os.path.join(folder, "test_package"))
    n = len(x_all) if not limit else min(int(limit), len(x_all))
    Y = meta["labels"][:n]
    levels = [int(v) for v in meta["levels"]]
    info = device_info()
    device_name = device_name or ("jetson" if info["machine"] in ("aarch64", "arm64") else "pc")
    say(f"Device '{device_name}': {info['machine']}, GPU {info['gpu']}, torch {info['torch']}")
    say(f"Test set: {n} recordings (fold 10), damage levels {levels[0]}-{levels[-1]} missing leads\n")

    rows = []
    for name, (u, c, d, size) in models.items():
        # warm-up with every batch shape used below, so one-off GPU start-up / kernel
        # compilation is not counted in the timed test
        for bs in sorted({1, min(batch_size, n), n % batch_size} - {0}):
            for _ in range(2):
                _forward(u, c, d, torch.from_numpy(np.array(x_all[:bs], np.float32)),
                         torch.from_numpy(meta["masks"][-1, :bs].astype(np.float32)), dec)
        _sync(d)
        test_time = 0.0
        per_level = []
        for li, lvl in enumerate(levels):
            P = []
            for s in range(0, n, batch_size):
                e = min(s + batch_size, n)
                xb = torch.from_numpy(np.array(x_all[s:e], np.float32))
                mb = torch.from_numpy(meta["masks"][li, s:e].astype(np.float32))
                _sync(d); t0 = time.perf_counter()
                P.append(_forward(u, c, d, xb, mb, dec))
                _sync(d); test_time += time.perf_counter() - t0
            P = np.concatenate(P)
            per_level.append((lvl, float(np.nanmean([auroc(Y[:, j], P[:, j]) for j in range(Y.shape[1])])),
                              macro_f1(Y, P, thr)))
        ts = []                                                      # one recording at a time
        mid = levels.index(6) if 6 in levels else len(levels) // 2
        for i in range(min(n_timing, n)):
            xb = torch.from_numpy(np.array(x_all[i:i + 1], np.float32))
            mb = torch.from_numpy(meta["masks"][mid, i:i + 1].astype(np.float32))
            _sync(d); t0 = time.perf_counter()
            _forward(u, c, d, xb, mb, dec)
            _sync(d); ts.append((time.perf_counter() - t0) * 1000)
        for lvl, a, f in per_level:
            rows.append({"device": device_name, "model": name, "n_mask": lvl, "macro_auroc": a, "macro_f1": f,
                         "test_time_s": test_time, "ms_per_record": float(np.median(ts)),
                         "size_mb": size, "compute": str(d), "n_records": n,
                         "gpu": info["gpu"], "torch": info["torch"]})
        say(f"  {name:<14} done: {test_time:6.1f} s for {n} x {len(levels)} recordings on {d}")
    df = pd.DataFrame(rows)
    out = os.path.join(folder, f"quantisation_results_{device_name}.csv")
    df.to_csv(out, index=False)
    if verbose:
        print_report(df)
        print(f"\nSaved {out}")
    return df


def print_report(df):
    names = list(dict.fromkeys(df.model))
    levels = sorted(int(v) for v in df.n_mask.unique())
    first = df.groupby("model", sort=False).first()
    base = "Non-quantised" if "Non-quantised" in names else names[0]
    W = 14 + 8 * (len(levels) + 1)
    hdr = f"  {'Model':<14}" + "".join(f"{l:>7} " for l in levels) + f"{'mean':>7}"
    for metric, title in (("macro_auroc", "MACRO AUROC"), ("macro_f1", "MACRO F1")):
        print(f"\n{'=' * W}\n  {title} at each damage level (number of missing leads), "
              f"'{df.device.iloc[0]}', {int(df.n_records.iloc[0])} recordings\n{'=' * W}")
        print(hdr)
        for k in names:
            v = df[df.model == k].set_index("n_mask")[metric]
            print(f"  {k:<14}" + "".join(f"{v.loc[l]:>7.4f} " for l in levels) + f"{v.mean():>7.4f}")
    print(f"\n{'=' * 92}\n  TIME and SIZE\n{'=' * 92}")
    print(f"  {'Model':<14} | {'Test time':>10} {'vs ' + base[:8]:>12} | {'Per recording':>13} | "
          f"{'Size on disk':>12} {'Saved':>7} | {'Runs on':>7}")
    print("  " + "-" * 90)
    for k in names:
        f = first.loc[k]
        print(f"  {k:<14} | {f.test_time_s:>8.1f} s {f.test_time_s / first.loc[base, 'test_time_s']:>11.2f}x | "
              f"{f.ms_per_record:>10.1f} ms | {f.size_mb:>9.1f} MB "
              f"{100 * (1 - f.size_mb / first.loc[base, 'size_mb']):>6.0f}% | {f.compute:>7}")
    print("\n  Test time = running the whole test (every recording at every damage level). Per recording ="
          " one\n  recording on its own (median). INT8 runs on the CPU (PyTorch has no INT8 GPU kernels).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="only the first N test recordings")
    ap.add_argument("--models", default=None, help="e.g. FP32,INT8 (default: all available)")
    ap.add_argument("--name", default=None, help="device name for the results file (default pc / jetson)")
    args = ap.parse_args()
    names = [s.strip() for s in args.models.split(",")] if args.models else None
    models = load_file_models(HERE, names)
    evaluate(models, HERE, args.limit, device_name=args.name)


if __name__ == "__main__":
    main()
