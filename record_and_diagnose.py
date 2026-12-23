#!/usr/bin/env python3
"""
AD8232 (Arduino) -> 10 s ECG -> test_record.hea/.dat -> reconstruct 12 leads -> diagnose.

1. Asks the Arduino (sketch ad8232_ecg/ad8232_ecg.ino) for a 10 s, 500 Hz recording
2. Converts ADC counts to millivolts
3. Saves it in PTB-XL format as  test_record.hea + test_record.dat  (12 leads; only the recorded
   lead holds data, the other 11 are zero and marked as missing)
4. Runs the model: reconstructs the 11 missing leads, prints the likelihood of
   each condition and the run time
5. Saves the reconstructed 12-lead ECG as  recon.hea + recon.dat  and  recon.png

The AD8232 records ONE lead, so 11 of 12 leads are reconstructed - the model's
hardest case (test-set macro AUROC ~0.80 with FP32/FP16, ~0.61 with INT8).

Usage (inside the jetson/ folder; close the Arduino Serial Monitor first)
    python3 record_and_diagnose.py                          # /dev/ttyACM0, Lead II, FP16 on GPU
    python3 record_and_diagnose.py --port /dev/ttyUSB0 --lead I
    python3 record_and_diagnose.py --model ecg_int8.pt
    python3 record_and_diagnose.py --simulate some_ptbxl.npy  # test without hardware
Needs: pyserial, numpy, scipy, wfdb, torch (+ matplotlib for recon.png)
"""
import argparse
import os
import time

import numpy as np
import torch

import jetson_infer as ji

HERE = os.path.dirname(os.path.abspath(__file__))
LEADS = ji.LEADS
FS, SECONDS = 500, 10


def acquire(port, baud=115200, n=FS * SECONDS, timeout_s=30):
    """Ask the Arduino for one recording -> (adc counts (n,), lead-off flags (n,))."""
    import serial                                                    # pip3 install pyserial
    with serial.Serial(port, baud, timeout=2) as ser:
        time.sleep(2.0)                                              # board resets when the port opens
        ser.reset_input_buffer()
        ser.write(b"R")
        adc, off = [], []
        t0 = time.time()
        print(f"Recording {SECONDS} s from {port} ... keep still")
        while True:
            line = ser.readline().decode(errors="ignore").strip()
            if line == "END":
                break
            if "," in line:
                a, o = line.split(",", 1)
                if a.lstrip("-").isdigit() and o.isdigit():
                    adc.append(int(a)); off.append(int(o))
            if time.time() - t0 > timeout_s:
                raise TimeoutError("no END from the Arduino - check the sketch and port")
    adc, off = np.array(adc, float), np.array(off, int)
    if len(adc) != n:
        print(f"WARNING: received {len(adc)} samples, expected {n}")
    return adc, off


def adc_to_mv(adc, vref=3.3, adc_bits=10, gain=1100.0):
    """ADC counts -> mV at the electrodes. AD8232 boards have a total gain of
    ~1100 V/V around a mid-supply reference; the reference is removed by taking
    off the mean (the model's own filter also removes any DC)."""
    volts = adc / (2 ** adc_bits - 1) * vref
    return (volts - volts.mean()) / gain * 1000.0


def save_wfdb(name, sig_mv, folder):
    import wfdb
    wfdb.wrsamp(name, fs=FS, units=["mV"] * 12, sig_name=LEADS, p_signal=np.asarray(sig_mv, float),
                fmt=["16"] * 12, adc_gain=[1000.0] * 12, baseline=[0] * 12, write_dir=folder)


def plot_recon(recon_mv, measured, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed - skipping recon.png)")
        return
    t = np.arange(len(recon_mv)) / FS
    fig, axes = plt.subplots(12, 1, figsize=(12, 16), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(t, recon_mv[:, i], lw=0.7, color="black" if i == measured else "tab:red")
        ax.set_ylabel(LEADS[i] + ("\n(recorded)" if i == measured else "\n(reconstructed)"),
                      rotation=0, labelpad=42, fontsize=8)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("12-lead ECG: recorded lead (black) + reconstructed leads (red)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/ttyACM0", help="Arduino port (or /dev/ttyUSB0)")
    ap.add_argument("--lead", default="II", choices=LEADS[:3], help="lead the electrodes record")
    ap.add_argument("--model", default=None, help="ecg_fp16.pt (default on GPU) / ecg_fp32.pt / ecg_int8.pt")
    ap.add_argument("--vref", type=float, default=3.3, help="Arduino ADC reference voltage (5.0 on an Uno)")
    ap.add_argument("--adc-bits", type=int, default=10, help="10 on Uno/Nano/Mega, 12 on Due/Zero")
    ap.add_argument("--gain", type=float, default=1100.0, help="AD8232 board total gain")
    ap.add_argument("--simulate", default=None,
                    help="(n, 12) .npy in mV - use its --lead column instead of the Arduino")
    args = ap.parse_args()

    li = LEADS.index(args.lead)
    if args.simulate:                                                # test without hardware
        lead_mv = np.load(args.simulate)[: FS * SECONDS, li].astype(float)
        off = np.zeros(len(lead_mv), int)
        print(f"SIMULATION: lead {args.lead} taken from {args.simulate}")
    else:
        adc, off = acquire(args.port)
        lead_mv = adc_to_mv(adc, args.vref, args.adc_bits, args.gain)
    if off.mean() > 0.05:
        print(f"WARNING: electrode off for {100 * off.mean():.0f}% of the recording - check the pads")

    # 12-lead array: the recorded lead in its column, the other 11 zero (= missing)
    sig = np.zeros((len(lead_mv), 12))
    sig[:, li] = lead_mv
    save_wfdb("test_record", sig, HERE)
    print(f"Saved {os.path.join(HERE, 'test_record')}.hea/.dat  ({len(lead_mv) / FS:.1f} s, {FS} Hz, lead {args.lead})")

    model_file = args.model or ("ecg_fp16.pt" if torch.cuda.is_available() else "ecg_fp32.pt")
    t = time.perf_counter()
    unet, clf, dev, bundle = ji.load_exported(os.path.join(HERE, model_file))
    print(f"Loaded {model_file} on {dev} ({time.perf_counter() - t:.1f} s)")

    raw, fs = ji.read_input(os.path.join(HERE, "test_record"))              # read back the saved file
    missing = np.ones(12, bool); missing[li] = False
    ji.run_record(unet, clf, bundle, raw, fs, missing, dev)          # warm-up
    res = ji.run_record(unet, clf, bundle, raw, fs, missing, dev)
    print("\n" + ji.format_report({bundle.get("format", "model").upper(): res}, bundle,
                                  title=f"AD8232 lead {args.lead} -> test",
                                  info={"Recording": f"{len(raw) / fs:.1f} s at {fs:g} Hz, 1 lead recorded",
                                        "Note": "11 of 12 leads reconstructed - treat as indicative"}))

    save_wfdb("recon", res["recon_mv"], HERE)
    plot_recon(res["recon_mv"], li, os.path.join(HERE, "recon.png"))
    print(f"Reconstructed 12-lead ECG -> recon.hea/.dat and recon.png in {HERE}")


if __name__ == "__main__":
    main()
