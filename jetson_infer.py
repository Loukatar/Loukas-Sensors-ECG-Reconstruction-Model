#!/usr/bin/env python3
"""
Standalone ECG diagnosis for ONE 10-second 12-lead recording - NVIDIA Jetson (or any PC).

Input : one recording (any leads may be missing)
Output: the likelihood of EACH diagnostic condition (NORM, MI, STTC, CD, HYP),
        plus the run time. Likelihoods are independent per condition - a
        recording can show several conditions - so they need not sum to 100%.

Pipeline (identical to the notebook):
    resample to the training rate -> filter (only if the models were trained
    on filtered signals) -> per-lead z-score -> mask missing leads -> U-Net
    reconstruction -> splice (measured leads kept) -> classifier -> sigmoid

Precisions:
    fp32  full precision (reference)                       GPU if available
    fp16  half precision                                   GPU only
    int8  8-bit post-training quantisation, calibrated on  CPU (PyTorch INT8 has no
          real ECGs (calib_inputs.npy)                     GPU kernels; on the Jetson
                                                           GPU use TensorRT for INT8)
Everything comes from ecg_deploy.pt (written by section 28.0 of the notebook).

Examples
    python3 jetson_infer.py                         # reads ./test_record (.hea + .dat, PTB-XL style)
    python3 jetson_infer.py --true STTC             # ... and checks against a known diagnosis
    python3 jetson_infer.py --missing V1,V2         # treat leads as missing
    python3 jetson_infer.py --compare               # fp32 vs fp16 vs int8
    python3 jetson_infer.py --model ecg_int8.pt     # one exported model file
    python3 jetson_infer.py --input other_record    # any other WFDB record / .npy / .csv
    python3 jetson_infer.py --benchmark --compare
Input: a WFDB record in PTB-XL style (needs `pip3 install wfdb`), or a .npy /
.csv of shape (n_samples, 12) in mV, lead order I, II, III, aVR, aVL, aVF, V1-V6.
"""
import argparse
import copy
import os
import time
import warnings

warnings.filterwarnings("ignore", message=".*torch.ao.quantization is deprecated.*")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, filtfilt, iirnotch, resample_poly

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------
# Reconstruction model - identical to the notebook's UNet1D (section 14.0)
# --------------------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=9):
        super().__init__()
        p = k // 2
        n_groups = min(8, out_ch)
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, k, padding=p),
            nn.GroupNorm(n_groups, out_ch),
            nn.GELU(),
            nn.Conv1d(out_ch, out_ch, k, padding=p),
            nn.GroupNorm(n_groups, out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class UNet1D(nn.Module):
    def __init__(self, in_ch=24, out_ch=12, base=32):
        super().__init__()
        self.enc1 = ConvBlock(in_ch,    base)
        self.enc2 = ConvBlock(base,     base*2)
        self.enc3 = ConvBlock(base*2,   base*4)
        self.enc4 = ConvBlock(base*4,   base*8)
        self.bott = ConvBlock(base*8,   base*16)
        self.pool = nn.MaxPool1d(2)

        self.up4  = nn.ConvTranspose1d(base*16, base*8, 2, stride=2)
        self.dec4 = ConvBlock(base*16, base*8)
        self.up3  = nn.ConvTranspose1d(base*8,  base*4, 2, stride=2)
        self.dec3 = ConvBlock(base*8,  base*4)
        self.up2  = nn.ConvTranspose1d(base*4,  base*2, 2, stride=2)
        self.dec2 = ConvBlock(base*4,  base*2)
        self.up1  = nn.ConvTranspose1d(base*2,  base,   2, stride=2)
        self.dec1 = ConvBlock(base*2,  base)

        self.out_conv = nn.Conv1d(base, out_ch, 1)

    def forward(self, x):
        L = x.shape[-1]
        pad = (16 - L % 16) % 16
        if pad: x = F.pad(x, (0, pad))
        out = self.core(x)
        if pad: out = out[..., :L]
        return out

    def core(self, x):
        """Network body for inputs whose length is a multiple of 16."""
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b  = self.bott(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b),  e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out_conv(d1)


# --------------------------------------------------------------------------
# Diagnostic classifier - identical to the notebook's ResNet1dWang (section 20.0)
# --------------------------------------------------------------------------
class AdaptiveConcatPool1d(nn.Module):
    def forward(self, x):
        return torch.cat([F.adaptive_avg_pool1d(x, 1),
                          F.adaptive_max_pool1d(x, 1)], dim=1).flatten(1)


class ConcatPoolHead(nn.Module):
    def __init__(self, nf, n_classes, lin_ftrs=(128,), p_drop=0.5):
        super().__init__()
        sizes = [nf * 2, *lin_ftrs, n_classes]
        drops = [p_drop / 2] + [p_drop] * len(lin_ftrs)
        layers = [AdaptiveConcatPool1d()]
        for i, (ni, no, p) in enumerate(zip(sizes[:-1], sizes[1:], drops)):
            layers += [nn.BatchNorm1d(ni), nn.Dropout(p), nn.Linear(ni, no)]
            if i < len(lin_ftrs):
                layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class BasicBlock1d(nn.Module):
    def __init__(self, in_ch, out_ch, ks=5, stride=1):
        super().__init__()
        self.c1 = nn.Conv1d(in_ch, out_ch, ks, stride=stride, padding=ks // 2, bias=False)
        self.b1 = nn.BatchNorm1d(out_ch)
        self.c2 = nn.Conv1d(out_ch, out_ch, ks, padding=ks // 2, bias=False)
        self.b2 = nn.BatchNorm1d(out_ch)
        self.short = (nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                                    nn.BatchNorm1d(out_ch))
                      if (in_ch != out_ch or stride != 1) else nn.Identity())

    def forward(self, x):
        r = self.short(x)
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.relu(h + r)


class ResNet1dWang(nn.Module):
    def __init__(self, in_ch=12, n_classes=5, inplanes=128, ks=5, p_drop=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, inplanes, 8, padding=4, bias=False),
            nn.BatchNorm1d(inplanes),
            nn.ReLU(inplace=True),
        )
        self.layer1 = BasicBlock1d(inplanes,     inplanes,     ks, stride=1)
        self.layer2 = BasicBlock1d(inplanes,     inplanes * 2, ks, stride=2)
        self.layer3 = BasicBlock1d(inplanes * 2, inplanes * 4, ks, stride=2)
        self.head = ConcatPoolHead(inplanes * 4, n_classes, lin_ftrs=(128,), p_drop=p_drop)

    def forward(self, x):
        h = self.layer3(self.layer2(self.layer1(self.stem(x))))
        return self.head(h)


# --------------------------------------------------------------------------
# Loading models at a given precision
# --------------------------------------------------------------------------
class _Int8UNet(nn.Module):
    """Pads to a multiple of 16 around the quantised U-Net body."""
    def __init__(self, qcore):
        super().__init__(); self.q = qcore
    def forward(self, x):
        L = x.shape[-1]
        return self.q(F.pad(x, (0, (16 - L % 16) % 16)))[..., :L]


class _CoreOnly(nn.Module):
    def __init__(self, unet):
        super().__init__(); self.m = unet
    def forward(self, x):
        return self.m.core(x)


def load_bundle(path=None):
    return torch.load(path or os.path.join(HERE, "ecg_deploy.pt"), map_location="cpu",
                      weights_only=True)


def _fp32_models(bundle):
    unet = UNet1D(**bundle["unet_config"]); unet.load_state_dict(bundle["unet_state"])
    clf = ResNet1dWang(**bundle["clf_config"]); clf.load_state_dict(bundle["clf_state"])
    return unet.eval(), clf.eval()


def _quantise_int8(unet, clf, bundle, calib):
    """Post-training static INT8 quantisation of both models (CPU), calibrated on
    real masked ECG inputs. Takes a few seconds; done once at start-up."""
    from torch.ao.quantization import QConfig, default_weight_observer, get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
    engines = torch.backends.quantized.supported_engines
    torch.backends.quantized.engine = next(e for e in ("x86", "fbgemm", "onednn", "qnnpack")
                                           if e in engines)
    qmap = get_default_qconfig_mapping(torch.backends.quantized.engine)
    qmap = qmap.set_object_type(nn.ConvTranspose1d,           # per-tensor for transposed convs
                                QConfig(activation=qmap.global_qconfig.activation,
                                        weight=default_weight_observer))
    dec = int(bundle["clf_decimate"])
    x = torch.from_numpy(np.asarray(calib, dtype=np.float32))
    x = F.pad(x, (0, (16 - x.shape[-1] % 16) % 16))
    pu = prepare_fx(_CoreOnly(copy.deepcopy(unet)).eval(), qmap, example_inputs=(x[:1],))
    pc = prepare_fx(copy.deepcopy(clf).eval(), qmap,
                    example_inputs=(torch.randn(1, 12, x.shape[-1] // max(dec, 1)),))
    with torch.no_grad():
        for i in range(0, len(x), 8):
            xb = x[i:i + 8]
            pu(xb)
            mk = xb[:, 12:24, :1]                                # mask channels (B, 12, 1)
            sp = xb[:, :12] + unet.core(xb) * mk                 # splice like deployment
            pc(sp if dec <= 1 else F.avg_pool1d(sp, dec, dec))
    return _Int8UNet(convert_fx(pu)).eval(), convert_fx(pc).eval()


META_KEYS = ["unet_config", "clf_config", "clf_decimate", "classes", "class_names", "thresholds",
             "lead_mean", "lead_std", "preprocess", "run_name"]
EXPORT_FILES = {"fp32": "ecg_fp32.pt", "fp16": "ecg_fp16.pt", "int8": "ecg_int8.pt"}


def export_models(bundle, out_dir=HERE, calib=None, verbose=True):
    """Write the three precision files next to ecg_deploy.pt. Each is self-contained
    (models + everything needed to preprocess and report) and runs like the original:
      ecg_fp32.pt  32-bit weights
      ecg_fp16.pt  16-bit weights (half the size)
      ecg_int8.pt  8-bit post-training-quantised models (TorchScript), calibrated on `calib`
    Returns {precision: path}."""
    import io
    meta = {k: bundle[k] for k in META_KEYS if k in bundle}
    paths = {}
    for prec, dt in (("fp32", torch.float32), ("fp16", torch.float16)):
        p = os.path.join(out_dir, EXPORT_FILES[prec])
        torch.save({**meta, "format": prec,
                    "unet_state": {k: v.to(dt) if v.is_floating_point() else v for k, v in bundle["unet_state"].items()},
                    "clf_state": {k: v.to(dt) if v.is_floating_point() else v for k, v in bundle["clf_state"].items()}}, p)
        paths[prec] = p
    if calib is not None:
        unet, clf = _fp32_models(bundle)
        qu, qc = _quantise_int8(unet, clf, bundle, calib)
        L = int(bundle["preprocess"].get("n_samples", 5000))
        dec = max(int(bundle["clf_decimate"]), 1)
        with torch.no_grad():
            tu = torch.jit.trace(qu, torch.from_numpy(np.asarray(calib[:1], np.float32)))
            tc = torch.jit.trace(qc, torch.randn(1, 12, L // dec))
        bu, bc = io.BytesIO(), io.BytesIO()
        torch.jit.save(tu, bu); torch.jit.save(tc, bc)
        p = os.path.join(out_dir, EXPORT_FILES["int8"])
        torch.save({**meta, "format": "int8", "quant_engine": torch.backends.quantized.engine,
                    "unet_ts": bu.getvalue(), "clf_ts": bc.getvalue()}, p)
        paths["int8"] = p
    if verbose:
        for prec, p in paths.items():
            print(f"  exported {prec.upper():<5} -> {p}  ({os.path.getsize(p) / 2**20:.1f} MB)")
    return paths


def load_exported(path, device=None):
    """Load an exported precision file -> (unet, clf, device, bundle-like dict)."""
    import io
    b = torch.load(path, map_location="cpu", weights_only=True)
    fmt = b.get("format", "fp32")
    if fmt == "int8":
        eng = b.get("quant_engine")
        engines = torch.backends.quantized.supported_engines
        torch.backends.quantized.engine = eng if eng in engines else next(
            e for e in ("x86", "fbgemm", "onednn", "qnnpack") if e in engines)
        unet = torch.jit.load(io.BytesIO(b["unet_ts"]), map_location="cpu").eval()
        clf = torch.jit.load(io.BytesIO(b["clf_ts"]), map_location="cpu").eval()
        return unet, clf, torch.device("cpu"), b
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if fmt == "fp16" and device.type != "cuda":
        raise RuntimeError("the FP16 model needs a GPU")
    unet = UNet1D(**b["unet_config"]); clf = ResNet1dWang(**b["clf_config"])
    if fmt == "fp16":
        unet.half(); clf.half()
    unet.load_state_dict(b["unet_state"]); clf.load_state_dict(b["clf_state"])
    return unet.eval().to(device), clf.eval().to(device), device, b


def load_models(bundle, precision="fp32", device=None, calib_path=None):
    """Returns (unet, clf, device) ready to run at the requested precision.
    INT8: uses the exported ecg_int8.pt if it exists, otherwise quantises now."""
    unet, clf = _fp32_models(bundle)
    if precision == "int8":
        exported = os.path.join(os.path.dirname(calib_path) if calib_path else HERE, EXPORT_FILES["int8"])
        if os.path.exists(exported):
            u, c, d, _ = load_exported(exported)
            return u, c, d
        calib = np.load(calib_path or os.path.join(HERE, "calib_inputs.npy"))
        qu, qc = _quantise_int8(unet, clf, bundle, calib)
        return qu, qc, torch.device("cpu")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unet.to(device); clf.to(device)
    if precision == "fp16":
        if device.type != "cuda":
            raise RuntimeError("fp16 needs a GPU")
        unet.half(); clf.half()
    return unet, clf, device


# --------------------------------------------------------------------------
# One recording
# --------------------------------------------------------------------------
def preprocess(sig_mv, fs_in, pre):
    """(n_samples, 12) raw mV -> (n_samples, 12) mV at pre['fs'], filtered only if
    the models were trained on filtered signals. Also flags all-NaN leads."""
    sig = np.asarray(sig_mv, dtype=np.float64)
    nan_lead = np.isnan(sig).all(axis=0)
    sig = np.nan_to_num(sig)
    fs = pre["fs"]
    if fs_in != fs:
        g = np.gcd(int(fs_in), int(fs))
        sig = resample_poly(sig, int(fs) // g, int(fs_in) // g, axis=0)
    flt = pre.get("filter")
    if flt:
        nyq = fs / 2
        lo, hi = flt["bandpass_hz"]
        b_bp, a_bp = butter(flt["bandpass_order"], [lo / nyq, hi / nyq], btype="band")
        b_n, a_n = iirnotch(flt["notch_hz"], Q=flt["notch_q"], fs=fs)
        sig = filtfilt(b_bp, a_bp, sig, axis=0)
        sig = filtfilt(b_n, a_n, sig, axis=0)
    return sig.astype(np.float32), nan_lead


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def run_record(unet, clf, bundle, raw_mv, fs_in, missing, device):
    """ONE recording -> {'probs': likelihood per condition, 'recon_mv', 'missing', 'times_ms'}"""
    t0 = time.perf_counter()
    sig, nan_lead = preprocess(raw_mv, fs_in, bundle["preprocess"])
    missing = np.asarray(missing, bool) | nan_lead
    mean = np.asarray(bundle["lead_mean"], dtype=np.float32)[:, None]
    std = np.asarray(bundle["lead_std"], dtype=np.float32)[:, None]
    x = (sig.T - mean) / std                                        # (12, L)
    dtype = torch.float16 if next(unet.parameters(), torch.empty(0)).dtype == torch.float16 \
        else torch.float32
    xt = torch.from_numpy(np.ascontiguousarray(x)).to(device, dtype)[None]
    mt = torch.from_numpy(missing.astype(np.float32)[:, None]).to(device, dtype)[None]
    _sync(device); t1 = time.perf_counter()

    inp = torch.cat([xt * (1 - mt), mt.expand_as(xt)], dim=1)       # masked leads + mask channels
    spliced = xt * (1 - mt) + unet(inp) * mt                        # keep measured leads
    _sync(device); t2 = time.perf_counter()

    dec = int(bundle["clf_decimate"])
    cin = spliced if dec <= 1 else F.avg_pool1d(spliced, dec, dec)
    probs = torch.sigmoid(clf(cin).float()).cpu().numpy()[0]
    _sync(device); t3 = time.perf_counter()

    recon_mv = (spliced.float().cpu().numpy()[0] * std + mean).T
    return {"probs": probs, "recon_mv": recon_mv, "missing": missing,
            "times_ms": {"preprocess": (t1 - t0) * 1e3, "reconstruction": (t2 - t1) * 1e3,
                         "classification": (t3 - t2) * 1e3, "total": (t3 - t0) * 1e3}}


def format_report(results, bundle, title="", true_labels=None, devices=None, info=None):
    """One recording: likelihood of every condition, the prediction (present if
    the likelihood reaches that condition's validation-tuned threshold), and -
    when the true diagnosis is known - whether each prediction is correct.
    `results` maps a precision name ('FP32', 'FP16', 'INT8') to run_record()."""
    names = list(results)
    classes, full = bundle["classes"], bundle["class_names"]
    thr = np.asarray(bundle.get("thresholds", [0.5] * len(classes)), dtype=float)
    miss = [l for l, m in zip(LEADS, results[names[0]]["missing"]) if m]
    line = "=" * 78
    out = [line, f"  ECG TEST: {title}", line]
    for k, v in (info or {}).items():
        out.append(f"  {k:<16}{v}")
    out.append(f"  {'Missing leads':<16}{', '.join(miss) if miss else 'none'}")
    if true_labels is not None:
        out.append(f"  {'True diagnosis':<16}{', '.join(true_labels) if true_labels else 'none'}")
    out.append("")
    hdr = f"  {'Condition':<30}{'Threshold':>9}"
    for n in names:
        hdr += f"{n + ' likelihood':>17}{'Prediction':>12}"
    if true_labels is not None:
        hdr += f"{'Actual':>10}"
    out.append(hdr)
    n_ok = {n: 0 for n in names}
    for j, c in enumerate(classes):
        row = f"  {c:<5} {full[j]:<24}{thr[j] * 100:>8.0f}%"
        actual = c in (true_labels or [])
        for n in names:
            p = results[n]["probs"][j]
            pred = p >= thr[j]
            mark = ""
            if true_labels is not None:
                ok = pred == actual
                n_ok[n] += ok
                mark = " ✓" if ok else " ✗"
            row += f"{p * 100:>16.1f}%{('PRESENT' if pred else 'absent') + mark:>12}"
        if true_labels is not None:
            row += f"{'PRESENT' if actual else 'absent':>10}"
        out.append(row)
    out.append("")
    for n in names:
        pred = [c for j, c in enumerate(classes) if results[n]["probs"][j] >= thr[j]]
        res = f"  {n}: predicted {', '.join(pred) if pred else 'no condition'}"
        if true_labels is not None:
            k = n_ok[n]
            res += (f"  ->  {'CORRECT' if k == len(classes) else 'NOT FULLY CORRECT'} "
                    f"({k}/{len(classes)} conditions right)")
        out.append(res)
        t = results[n]["times_ms"]
        out.append(f"      run time {t['total']:.1f} ms  (preprocessing {t['preprocess']:.1f} | "
                   f"reconstruction {t['reconstruction']:.1f} | classification "
                   f"{t['classification']:.1f})" + (f"  on {devices[n]}" if devices else ""))
    out.append("  Likelihoods are independent per condition (a recording can show several), so they "
               "need not sum to 100%.\n  PRESENT = likelihood at or above the condition's threshold "
               "(tuned on validation data).")
    out.append(line)
    return "\n".join(out)


def read_input(path):
    """Returns (array (n_samples, 12) in mV, fs or None)."""
    if path.endswith(".npy"):
        a = np.load(path)
    elif path.endswith(".csv"):
        a = np.loadtxt(path, delimiter=",")
    else:
        import wfdb                                                 # WFDB record
        rec = wfdb.rdrecord(path)
        return rec.p_signal, rec.fs
    a = np.asarray(a, dtype=np.float64)
    if a.shape[0] == 12 and a.shape[1] != 12:
        a = a.T
    if a.ndim != 2 or a.shape[1] != 12:
        raise ValueError(f"{path}: expected (n_samples, 12), got {a.shape}")
    return a, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default=os.path.join(HERE, "ecg_deploy.pt"))
    ap.add_argument("--input", default=os.path.join(HERE, "test_record"),
                    help="one recording: WFDB record name in PTB-XL style (default: 'test_record' "
                         "next to this script, i.e. test_record.hea + .dat), or .npy / .csv")
    ap.add_argument("--true", default=None,
                    help="known diagnosis to check against, e.g. STTC or MI,CD (optional)")
    ap.add_argument("--fs", type=float, default=None, help="sampling rate of the input (Hz)")
    ap.add_argument("--missing", default="", help="comma-separated missing leads, e.g. V1,V2")
    ap.add_argument("--auto-missing", action="store_true",
                    help="also treat flat / unrecorded leads as missing")
    ap.add_argument("--precision", choices=["fp32", "fp16", "int8"], default="fp32",
                    help="uses the exported ecg_<precision>.pt if present")
    ap.add_argument("--model", default=None,
                    help="run one exported model file directly, e.g. ecg_int8.pt")
    ap.add_argument("--compare", action="store_true",
                    help="run fp32, fp16 (GPU only) and int8 on the same recording")
    ap.add_argument("--save-recon", default=None, help="save the reconstructed ECG (.npy, mV)")
    ap.add_argument("--benchmark", action="store_true", help="time 50 synthetic recordings")
    args = ap.parse_args()

    folder = os.path.dirname(os.path.abspath(args.bundle))
    models = {}
    if args.model:                                                  # one exported file
        t = time.perf_counter()
        u, c, d, bundle = load_exported(args.model)
        models[bundle.get("format", "model").upper()] = (u, c, d)
        print(f"Loaded {args.model} on {d} ({time.perf_counter() - t:.1f} s)")
    else:
        bundle = load_bundle(args.bundle)
        precs = ["fp32", "fp16", "int8"] if args.compare else [args.precision]
        if "fp16" in precs and not torch.cuda.is_available():
            precs.remove("fp16")
        for p in precs:
            t = time.perf_counter()
            exported = os.path.join(folder, EXPORT_FILES[p])
            if os.path.exists(exported):                            # use the exported model file
                u, c, d, _ = load_exported(exported)
                models[p.upper()] = (u, c, d)
                src = os.path.basename(exported)
            else:                                                   # build it from ecg_deploy.pt
                models[p.upper()] = load_models(bundle, p, calib_path=os.path.join(folder, "calib_inputs.npy"))
                src = "ecg_deploy.pt"
            print(f"Loaded {p.upper()} ({src}) on {models[p.upper()][2]} ({time.perf_counter() - t:.1f} s)")
    pre = bundle["preprocess"]
    flt = pre.get("filter")
    print(f"Models '{bundle.get('run_name', '?')}'; input {pre['fs']} Hz, "
          + (f"filter {flt['bandpass_hz']} Hz + {flt['notch_hz']} Hz notch" if flt else "no filtering"))

    named = [s.strip() for s in args.missing.split(",") if s.strip()]
    bad = [s for s in named if s not in LEADS]
    if bad:
        ap.error(f"unknown lead(s) {bad}; use {LEADS}")

    L = int(pre.get("n_samples", 5000))
    for u, c, d in models.values():                                 # warm-up (GPU start-up)
        run_record(u, c, bundle, np.random.randn(L, 12) * 0.1, pre["fs"], np.zeros(12, bool), d)

    if args.benchmark:
        for name, (u, c, d) in models.items():
            tot = [run_record(u, c, bundle, np.random.randn(L, 12) * 0.1, pre["fs"],
                              np.random.rand(12) < 0.5, d)["times_ms"]["total"] for _ in range(50)]
            print(f"{name} on {d}: run time per recording mean {np.mean(tot):.1f} ms, "
                  f"median {np.median(tot):.1f} ms, 95th pct {np.percentile(tot, 95):.1f} ms")
        return

    is_file = os.path.exists(args.input) or os.path.exists(args.input + ".hea")
    if not is_file:
        ap.error(f"no recording found at {args.input} (expected {args.input}.hea + .dat)")
    raw, fs_file = read_input(args.input)
    fs_in = args.fs or fs_file or pre["fs"]
    missing = np.array([l in named for l in LEADS])
    if args.auto_missing:
        sig, _ = preprocess(raw, fs_in, pre)
        missing |= sig.std(axis=0) < pre.get("min_lead_std_mv", 0.005)
    results = {n: run_record(u, c, bundle, raw, fs_in, missing, d) for n, (u, c, d) in models.items()}
    truth = None
    if args.true is not None:
        truth = [s.strip() for s in args.true.split(",") if s.strip()]
        bad = [s for s in truth if s not in bundle["classes"]]
        if bad:
            ap.error(f"unknown condition(s) {bad}; use {bundle['classes']}")
    print("\n" + format_report(results, bundle, title=os.path.basename(args.input), true_labels=truth,
                               devices={n: str(m[2]) for n, m in models.items()},
                               info={"Recording": f"{len(raw) / fs_in:.1f} s at {fs_in:g} Hz, "
                                                  f"{raw.shape[1]} leads"}))
    if args.save_recon:
        np.save(args.save_recon, results[list(results)[0]]["recon_mv"])
        print(f"Reconstructed ECG saved to {args.save_recon}")


if __name__ == "__main__":
    main()
