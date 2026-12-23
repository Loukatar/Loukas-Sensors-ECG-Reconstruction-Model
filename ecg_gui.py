#!/usr/bin/env python3
"""
Graphical ECG test - watch ONE 10-second recording being loaded, its missing
leads reconstructed, and the diagnosis made.

Stage 1  Loading         the recorded leads are drawn left to right; missing leads are greyed out
Stage 2  Reconstructing  the missing leads are drawn in (coloured), over the true signal if the
                         file contains it (faint grey) so you can judge the reconstruction
Stage 3  Classifying     likelihood bars per condition grow to their value, with each
                         condition's threshold; then the FINAL DECISION is shown

Examples
    python3 ecg_gui.py                                   # test_record, FP32
    python3 ecg_gui.py --missing I, III, aVR             # spaces after commas are fine
    python3 ecg_gui.py --compare --missing II,V1,V2,V5   # FP32 vs FP16 vs INT8
    python3 ecg_gui.py --model ecg_fp16.pt --true STTC
    python3 ecg_gui.py --no-animate                      # final picture straight away
The final picture is always saved to results/gui_<date>.png. Without a screen
(e.g. over SSH) it is only saved.
Needs: matplotlib (+ python3-tk for the window: sudo apt install python3-tk)
"""
import argparse
import os
import re
import time
from datetime import datetime

import numpy as np
import torch

import matplotlib
if os.name != "nt" and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    matplotlib.use("Agg")                                       # no screen: save only
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec

import jetson_infer as ji

HERE = os.path.dirname(os.path.abspath(__file__))
LEADS = ji.LEADS
COLOURS = {"FP32": "#d62728", "FP16": "#ff7f0e", "INT8": "#2ca02c", "MODEL": "#d62728"}


# --------------------------------------------------------------------------
def parse_leads(tokens):
    """['I,', 'III,', 'aVR'] or ['I,III,aVR'] -> ['I', 'III', 'aVR'] (validated)."""
    out = [s for s in re.split(r"[,\s]+", " ".join(tokens or [])) if s]
    bad = [s for s in out if s not in LEADS]
    if bad:
        raise SystemExit(f"unknown lead(s) {bad}; use {LEADS}")
    return out


def true_from_header(path):
    """'diagnosis: STTC' comment in a WFDB header -> ['STTC'] (None if absent)."""
    try:
        import wfdb
        for c in wfdb.rdheader(path).comments or []:
            if c.lower().startswith("diagnosis:"):
                return [s.strip() for s in c.split(":", 1)[1].split(",") if s.strip()]
    except Exception:
        pass
    return None


def load_all(args):
    folder = HERE
    models = {}
    if args.model:
        u, c, d, bundle = ji.load_exported(args.model if os.path.isabs(args.model)
                                           else os.path.join(folder, args.model))
        models[bundle.get("format", "model").upper()] = (u, c, d)
        return models, bundle
    bundle = ji.load_bundle(os.path.join(folder, "ecg_deploy.pt"))
    precs = ["fp32", "fp16", "int8"] if args.compare else [args.precision]
    if "fp16" in precs and not torch.cuda.is_available():
        precs.remove("fp16")
    for p in precs:
        f = os.path.join(folder, ji.EXPORT_FILES[p])
        if os.path.exists(f):
            u, c, d, _ = ji.load_exported(f)
        else:
            u, c, d = ji.load_models(bundle, p, calib_path=os.path.join(folder, "calib_inputs.npy"))
        models[p.upper()] = (u, c, d)
    return models, bundle


def decision_text(probs, bundle):
    thr = np.asarray(bundle["thresholds"], float)
    present = [bundle["class_names"][j] for j in np.argsort(-probs) if probs[j] >= thr[j]]
    return " + ".join(present) if present else "No condition above its threshold"


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=os.path.join(HERE, "test_record"),
                    help="WFDB record (default test_record) or .npy / .csv")
    ap.add_argument("--fs", type=float, default=None)
    ap.add_argument("--missing", nargs="*", default=[], help="leads to remove, e.g. I,III,aVR")
    ap.add_argument("--true", default=None, help="known diagnosis, e.g. STTC (default: from the header)")
    ap.add_argument("--precision", choices=["fp32", "fp16", "int8"], default="fp32")
    ap.add_argument("--model", default=None, help="one exported model file, e.g. ecg_fp16.pt")
    ap.add_argument("--compare", action="store_true", help="FP32 vs FP16 vs INT8")
    ap.add_argument("--no-animate", action="store_true", help="show the final picture straight away")
    ap.add_argument("--speed", type=float, default=1.0, help="animation speed factor (2 = twice as fast)")
    ap.add_argument("--save-gif", default=None, help="also save the animation as a GIF")
    args = ap.parse_args()

    missing_named = parse_leads(args.missing)
    print("Loading models ...")
    models, bundle = load_all(args)
    raw, fs_file = ji.read_input(args.input)
    fs_in = args.fs or fs_file or bundle["preprocess"]["fs"]
    pre = bundle["preprocess"]
    fs = pre["fs"]

    # the recording as the model sees it (filtered, at the model's rate) + the truth for masked leads
    sig, nan_lead = ji.preprocess(raw, fs_in, pre)
    missing = np.isin(LEADS, missing_named) | nan_lead
    truth_available = ~nan_lead & (sig.std(axis=0) > pre.get("min_lead_std_mv", 0.005))
    true_dx = ([s.strip() for s in args.true.split(",")] if args.true else true_from_header(args.input))

    results = {}
    for n, (u, c, d) in models.items():                           # warm-up, then the timed run
        ji.run_record(u, c, bundle, raw, fs_in, missing, d)
        results[n] = ji.run_record(u, c, bundle, raw, fs_in, missing, d)
    names = list(results)
    missing = results[names[0]]["missing"]
    t = np.arange(len(sig)) / fs
    step = 2 if len(t) > 3000 else 1                              # draw every 2nd sample (smoother)
    t_d, sig_d = t[::step], sig[::step]
    rec_d = {n: r["recon_mv"][::step] for n, r in results.items()}

    # ---------------- figure -------------------------------------------------------------
    fig = plt.figure(figsize=(17, 9.5))
    try:
        fig.canvas.manager.set_window_title("ECG reconstruction + diagnosis")
    except Exception:
        pass
    gs = GridSpec(12, 2, width_ratios=[2.35, 1], hspace=0.12, wspace=0.27,
                  left=0.06, right=0.98, top=0.90, bottom=0.05)
    title = os.path.basename(args.input)
    fig.suptitle(f"ECG test: {title}   |   {len(sig) / fs:.1f} s at {fs} Hz   |   missing leads: "
                 f"{', '.join(l for l, m in zip(LEADS, missing) if m) or 'none'}",
                 fontsize=13, fontweight="bold")
    status = fig.text(0.06, 0.935, "", fontsize=12, color="#1f4e8a", fontweight="bold")

    lead_axes, rec_lines, rec_rec_lines, cursors = [], [], {n: [] for n in names}, []
    for i, lead in enumerate(LEADS):
        ax = fig.add_subplot(gs[i, 0])
        lead_axes.append(ax)
        stack = [sig_d[:, i]] + ([r[:, i] for r in rec_d.values()] if missing[i] else [])
        lo, hi = min(s.min() for s in stack), max(s.max() for s in stack)
        pad = max(0.15 * (hi - lo), 0.1)
        ax.set_xlim(0, t[-1]); ax.set_ylim(lo - pad, hi + pad)
        ax.set_yticks([]); ax.tick_params(axis="x", labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if i < 11:
            ax.set_xticklabels([])
        ax.set_ylabel(lead, rotation=0, labelpad=18, fontsize=10, fontweight="bold",
                      color="#b00000" if missing[i] else "black", va="center")
        if missing[i]:
            ax.set_facecolor("#f1f1f1")
            ax.text(0.995, 0.92, "MISSING - reconstructed", transform=ax.transAxes, ha="right", va="top",
                    fontsize=8, color="#b00000", fontweight="bold", alpha=0.8, zorder=5)
            if truth_available[i]:                                # wide grey band = actual signal
                tl, = ax.plot([], [], color="#9e9e9e", lw=3.4, alpha=0.6, zorder=1,
                              solid_capstyle="round")
            else:
                tl = None
            rec_lines.append(tl)
            for z, n in enumerate(names[::-1]):                   # FP32 drawn last (on top)
                ln, = ax.plot([], [], color=COLOURS.get(n, "#d62728"), lw=1.0, zorder=2 + z)
                rec_rec_lines[n].append(ln)
        else:
            ln, = ax.plot([], [], color="black", lw=0.8)
            rec_lines.append(ln)
            for n in names:
                rec_rec_lines[n].append(None)
        cursors.append(ax.axvline(0, color="#1f4e8a", lw=1, alpha=0))
    lead_axes[-1].set_xlabel("time (s)")
    handles = [plt.Line2D([], [], color="black", lw=1, label="recorded")] + \
              [plt.Line2D([], [], color=COLOURS.get(n, "#d62728"), lw=1.5, label=f"reconstructed ({n})")
               for n in names] + \
              ([plt.Line2D([], [], color="#9e9e9e", lw=3.4, alpha=0.6, label="actual signal (hidden from the model)")]
               if (missing & truth_available).any() else [])
    lead_axes[0].legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=len(handles),
                        fontsize=8, frameon=False)

    # likelihood bars
    axb = fig.add_subplot(gs[0:7, 1])
    classes, cnames = bundle["classes"], bundle["class_names"]
    thr = np.asarray(bundle["thresholds"], float)
    K, P = len(classes), len(names)
    h = 0.8 / P
    bars = {}
    for k, n in enumerate(names):
        y = np.arange(K)[::-1] + (P - 1 - 2 * k) * h / 2
        bars[n] = axb.barh(y, np.zeros(K), h * 0.92, color=COLOURS.get(n, "#d62728"), label=n)
    vals = {n: [axb.text(0, 0, "", va="center", fontsize=8) for _ in range(K)] for n in names}
    for j in range(K):
        yj = K - 1 - j
        axb.plot([thr[j] * 100] * 2, [yj - 0.45, yj + 0.45], color="black", lw=1.6, ls="--")
    axb.set_yticks(np.arange(K)[::-1])
    axb.set_yticklabels([f"{c}\n{nm.replace(' ', chr(10), 1) if len(nm) > 16 else nm}"
                         for c, nm in zip(classes, cnames)], fontsize=9)
    if true_dx:
        for lab in axb.get_yticklabels():
            if lab.get_text().split("\n")[0] in true_dx:
                lab.set_fontweight("bold")
    axb.set_xlim(0, 115); axb.set_xlabel("likelihood (%)   - - -  decision threshold")
    axb.set_title("Likelihood of each condition", fontsize=11, fontweight="bold")
    axb.grid(axis="x", alpha=0.3)
    if P > 1:
        axb.legend(loc="lower right", fontsize=8)

    # decision + run time panel
    axd = fig.add_subplot(gs[8:12, 1]); axd.axis("off")
    dec_text = axd.text(0.0, 1.0, "", va="top", ha="left", fontsize=10.5, family="monospace",
                        transform=axd.transAxes)

    def final_text():
        lines = []
        for n in names:
            r = results[n]
            lines.append(f"FINAL DECISION ({n}):")
            lines.append(f"  {decision_text(r['probs'], bundle)}")
            if true_dx is not None:
                pred = {classes[j] for j in range(K) if r["probs"][j] >= thr[j]}
                ok = sum((c in pred) == (c in true_dx) for c in classes)
                lines.append(f"  {'CORRECT' if ok == K else 'NOT FULLY CORRECT'} ({ok}/{K})"
                             f"  - recorded: {', '.join(true_dx) or 'none'}")
            tm = r["times_ms"]
            lines.append(f"  run time {tm['total']:.1f} ms on {models[n][2]}")
            lines.append("")
        return "\n".join(lines).rstrip()

    # ---------------- animation ----------------------------------------------------------------
    n_load, n_rec, n_cls, n_hold = (np.array([45, 45, 25, 10]) / max(args.speed, 0.1)).astype(int) + 1
    total = n_load + n_rec + n_cls + n_hold
    L = len(t_d)

    def draw(frame):
        if frame < n_load:                                         # stage 1: loading
            k = int(L * (frame + 1) / n_load)
            status.set_text(f"1/3  Loading recording ...  {t_d[k - 1]:.1f} s")
            for i in range(12):
                if not missing[i]:
                    rec_lines[i].set_data(t_d[:k], sig_d[:k, i])
                cursors[i].set_xdata([t_d[k - 1]] * 2); cursors[i].set_alpha(0.6)
        elif frame < n_load + n_rec:                               # stage 2: reconstructing
            k = int(L * (frame - n_load + 1) / n_rec)
            status.set_text(f"2/3  Reconstructing missing leads ...  {t_d[k - 1]:.1f} s")
            for i in range(12):
                if not missing[i]:
                    rec_lines[i].set_data(t_d, sig_d[:, i]); cursors[i].set_alpha(0)
                    continue
                if rec_lines[i] is not None:
                    rec_lines[i].set_data(t_d[:k], sig_d[:k, i])
                for n in names:
                    rec_rec_lines[n][i].set_data(t_d[:k], rec_d[n][:k, i])
                cursors[i].set_xdata([t_d[k - 1]] * 2); cursors[i].set_alpha(0.6)
        elif frame < n_load + n_rec + n_cls:                       # stage 3: classifying
            f = (frame - n_load - n_rec + 1) / n_cls
            status.set_text("3/3  Classifying ...")
            for c in cursors:
                c.set_alpha(0)
            for n in names:
                for j, b in enumerate(bars[n]):
                    w = results[n]["probs"][j] * 100 * f
                    b.set_width(w)
                    vals[n][j].set_position((w + 1, b.get_y() + b.get_height() / 2))
                    vals[n][j].set_text(f"{w:.1f}%")
        else:                                                      # done
            status.set_text("Done")
            dec_text.set_text(final_text())
        return []

    def finish_static():
        for f in range(total):
            draw(f)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    png = os.path.join(HERE, "results", f"gui_{stamp}.png")

    headless = matplotlib.get_backend().lower() == "agg"
    if args.no_animate or headless:
        finish_static()
        fig.savefig(png, dpi=110)
        print(f"Saved {png}")
        if not headless:
            plt.show()
        return

    anim = FuncAnimation(fig, draw, frames=total, interval=40, repeat=False)
    if args.save_gif:
        anim.save(args.save_gif, writer="pillow", fps=25)
        print(f"Saved {args.save_gif}")

    def on_close(_):
        fig.savefig(png, dpi=110)
    fig.canvas.mpl_connect("close_event", on_close)
    timer = fig.canvas.new_timer(interval=int(total * 40 + 500))
    timer.single_shot = True
    timer.add_callback(lambda: (fig.savefig(png, dpi=110), print(f"Saved {png}")))
    timer.start()
    plt.show()


if __name__ == "__main__":
    main()
