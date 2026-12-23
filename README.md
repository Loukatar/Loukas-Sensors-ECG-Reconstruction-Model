# Loukas-Sensors-ECG-Reconstruction-Model



# Missing-Lead ECG Reconstruction and Diagnosis on PTB-XL, with Edge Deployment

This repository contains the code, trained models, result tables and deployment files for a two-stage system:

1. **Reconstruction.** A mask-aware 1-D U-Net rebuilds the missing leads of a 10 s, 500 Hz, 12-lead ECG from the leads that remain. Measured leads are kept as recorded ("spliced"); only the missing leads are replaced.
2. **Diagnosis.** A ResNet1D classifier (the "Wang" architecture from the PTB-XL benchmark, 100 Hz input) predicts the five PTB-XL diagnostic superclasses: NORM, MI, STTC, CD and HYP.

The system was evaluated at every damage level (0–11 missing leads) on PTB-XL fold 10, quantised to FP32, FP16 and INT8, and run on an NVIDIA Jetson Orin Nano. The Jetson set-up includes a live single-lead capture from an AD8232 sensor.

## Headline results

Final model `sweep_v1_best`, PTB-XL fold 10 (1,118 records). Source: `checkpoints/benchmark_by_damage_sweep_v1_best.csv`.

| Missing leads | Whole-lead PCC | RMSE (mV) | Macro AUROC, zero-filled | Macro AUROC, reconstructed | Macro F1, reconstructed |
|---|---|---|---|---|---|
| 0 | — | — | 0.920 | 0.920 | 0.744 |
| 3 | 0.972 | 0.041 | 0.888 | 0.919 | 0.739 |
| 6 | 0.959 | 0.046 | 0.816 | 0.913 | 0.721 |
| 9 | 0.907 | 0.063 | 0.653 | 0.893 | 0.702 |
| 11 | 0.785 | 0.095 | 0.497 | 0.809 | 0.527 |

"Zero-filled" leaves the missing leads as zeros; "reconstructed" replaces them with the U-Net output. Reconstruction metrics are computed on the missing leads only, in millivolts.

---

## 1. Repository layout

```
project.ipynb                 Main notebook: the whole pipeline, sections 1.0-29.0
README.md                     This file
checkpoints/                  Trained models (.pt) and result tables (.csv); the notebook writes both here
jetson/                       Edge deployment: scripts, exported models, frozen test set, demo media
  ad8232_ecg/                 Arduino sketch for the AD8232 single-lead sensor
  results/                    Screenshots, GUI figures and videos from the Jetson
  test_package/               Frozen fold-10 test set and masks used by the quantisation benchmark
```

The PTB-XL dataset isn't included. See §3.

---

## 2. Software requirements

| | Development PC | Jetson Orin Nano |
|---|---|---|
| OS / arch | Windows 11, x86-64 | JetPack (Ubuntu), aarch64 |
| GPU | AMD Radeon RX 9070 XT | Orin (integrated) |
| Python | 3.12.10 | 3.12 |
| PyTorch | 2.9.1 + ROCm 7.2.1 | 2.14.1 + CUDA 13.2 (NVIDIA JetPack wheel) |

Other packages used on the PC: numpy 2.4.4, scipy 1.17.1, pandas 3.0.3, scikit-learn 1.8.0, wfdb 4.3.1, matplotlib 3.10.9 and ipykernel 7.3.0.

The Jetson needs numpy, scipy and wfdb. It also needs pandas and scikit-learn for the benchmark, matplotlib and python3-tk for the GUI, and pyserial for the sensor.

Any CUDA or ROCm build of PyTorch works for the notebook. The Jetson needs NVIDIA's wheel for its JetPack version.

---

## 3. Data

The notebook uses **PTB-XL v1.0.1** (Wagner et al., 2020), available from PhysioNet: <https://physionet.org/content/ptb-xl/1.0.1/>. It's released under the CC BY 4.0 licence.

1. Download the dataset.
2. Either place the folder `ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1/` next to `project.ipynb`, or set the environment variable `PTBXL_PATH` to its location.

Section 4.0 of the notebook raises a clear error if the dataset can't be found.

**Subset.** The models were trained and evaluated on the **first 10,000 PTB-XL records (by `ecg_id`) that have at least one diagnostic superclass** (`N_RECORDS = 10000`, section 4.0). The full labelled set is about 21.4k records. The subset was used because of memory limits when loading 500 Hz signals as float32. The official stratified folds give the split: folds 1–8 for training, fold 9 for validation and fold 10 for testing (1,118 records). This keeps every patient in only one split. Set `N_RECORDS = None` to use all records.

Only the 500 Hz records (`records500/`) are read. The classifier input is decimated to 100 Hz inside the pipeline.

---

## 4. The notebook: `project.ipynb`

Run it from the repository folder: it reads and writes `checkpoints/` and `jetson/` using relative paths. The figures are saved as cell outputs in the sections marked 🖼.

| Section | Purpose | Writes |
|---|---|---|
| 1.0–3.0 | Environment check, imports, GPU check | — |
| 4.0–5.0 | Load the metadata, map SCP codes to the 5 superclasses, drop unlabelled records, select the subset | — |
| 6.0–9.0 | Load the 500 Hz WFDB signals, inspect a record, plot 12 leads 🖼 | — |
| 10.0 | Band-pass (0.5–40 Hz) and 50 Hz notch filtering, zero-phase 🖼 | — |
| 11.0 | Patient-safe split with the official folds (1–8 / 9 / 10) | — |
| 12.0–13.0 | Dataset class; per-lead z-score with statistics from the training set only | — |
| 14.0–15.0 | U-Net, metrics, multi-lead R-peak detection, P/Q/R/S/ST/T component windows, hybrid loss 🖼 | — |
| 16.0–17.0 | Training (random 1–11 missing leads, damage-weighted sampling, fixed validation masks) and training curves 🖼 | — |
| 18.0 | Manual damage tests with reconstruction overlays 🖼 | — |
| 19.0 | Save the U-Net | `checkpoints/unet_<run>.pt` |
| 20.0–24.0 | Classifier training and the classifier verification protocol: memorisation test, stripped-back training, logistic-regression sanity check, input inspection 🖼 | `checkpoints/classifier_resnet1d_wang.pt` |
| 25.0 | Benchmark set-up; per-class decision thresholds tuned on validation data, then frozen | — |
| 26.0 | Benchmark at every damage level: reconstruction fidelity, and zero-filled vs reconstructed diagnosis 🖼 | `checkpoints/benchmark_by_damage[_perclass]_<run>.csv` |
| 27.0 | Two-stage hyperparameter sweep (resumable) 🖼 | `checkpoints/hparam_sweep_v1.csv`, `checkpoints/unet_sweep_v1_*.pt` |
| 28.0 | Export the deployment bundle and the FP32, FP16 and INT8 models | `jetson/ecg_deploy.pt`, `jetson/ecg_fp32/fp16/int8.pt`, `jetson/calib_inputs.npy` |
| 28.1 | Quantisation benchmark on the PC 🖼 | `jetson/test_package/`, `jetson/quantisation_results_pc.csv` |
| 29.0 | Single-record deployment test | `jetson/ecg_deploy.pt` (rewritten from the model in memory), `jetson/test_record.*` |

---

## 5. `checkpoints/`: models and result tables

### Models

| File | Description |
|---|---|
| **`unet_sweep_v1_best.pt`** | **The final reconstruction U-Net.** It's the winner of the sweep (trial `s2_s1_017_e100`, best epoch 93 of 100). It stores the weights, loss configuration, damage-sampling weights, normalisation statistics, preprocessing settings, train/val/test IDs and training history. |
| **`classifier_resnet1d_wang.pt`** | **The final diagnostic classifier**: ResNet1D-Wang, 5 superclasses, input decimated ×5 to 100 Hz, trained on clean signals. |
| `unet_hybrid_hidamage_v1.pt` | The first hybrid-loss model with damage-weighted sampling, from before the sweep (best epoch 48). It's used for the loss-development comparison. |
| `unet_sweep_v1_s2_s1_{017,031,081,102}_{e50,e100}.pt` | The 8 stage-2 sweep finalists (4 configurations × 50 or 100 epochs). `s2_s1_017_e100` has the same weights as `unet_sweep_v1_best.pt`. |

### Final configuration (from `hparam_sweep_v1.csv` and the checkpoint)

| Setting | Value |
|---|---|
| U-Net | 24 input channels (12 masked leads + 12 mask channels), 12 output leads, base width 32, GroupNorm |
| Optimiser | AdamW, cosine learning-rate decay, gradient clipping |
| Learning rate | 5 × 10⁻⁴ |
| Batch size | 16 |
| Weight decay | 1 × 10⁻³ |
| Component-loss weight | 1.0 (whole-signal MSE + 1.0 × balanced P/Q/R/S/ST/T term) |
| Damage sampling | `hidamage` (higher damage levels sampled more often) |
| Epochs | 100 (best epoch 93, chosen on validation loss with fixed masks) |
| Sweep | 167 trials: 159 short stage-1 trials, then the top 4 configurations retrained for 50 and 100 epochs in stage 2 |

The runner-up (`s2_s1_081_e100`: LR 3 × 10⁻⁴, weight decay 10⁻⁴) scored 0.88400 against the winner's 0.88407. The top configurations are effectively tied.

### Result tables

| File | Description |
|---|---|
| **`benchmark_by_damage_sweep_v1_best.csv`** | **Final results** for 0–11 missing leads: whole-lead PCC, RMSE, MAE, R² and SNR; PCC and MAE per component (P, Q, R, S, ST, T); balanced component scores; macro AUROC and F1 for zero-filled vs reconstructed input |
| **`benchmark_by_damage_perclass_sweep_v1_best.csv`** | **Final per-class AUROC and F1** (NORM, MI, STTC, CD, HYP) for each damage level |
| `hparam_sweep_v1.csv` | The full sweep log: hyperparameters, best epoch, score, PCC and balanced score at 2/5/8/11 missing leads, run time |
| `benchmark_by_damage_original_mse.csv` | Loss development, step 1: whole-signal MSE baseline |
| `benchmark_by_damage[_perclass]_qrs_only.csv` | Loss development: QRS-only component loss |
| `benchmark_by_damage[_perclass]_qrs_only_run2.csv` | The same QRS-only configuration retrained, to show run-to-run variance |
| `benchmark_by_damage[_perclass]_hybrid_hidamage_v1.csv` | Loss development: hybrid loss with damage-weighted sampling, before the sweep |
| `results_resnet1d_wang.csv` | An early, faulty classifier result (AUROC about 0.61, specificity about 0.17: the classifier predicted "present" for almost everything). It's kept as a record of why the classifier verification protocol (sections 20.0–24.0) was needed. It's not a final result. |
| `benchmark_by_damage_perclass.csv` | Per-class results from an early, unnamed run. Its companion summary file and model have been deleted. |

---

## 6. `jetson/`: edge deployment

Copy this folder to the Jetson. `jetson/README.md` covers set-up and the command-line options. The scripts find their files relative to their own location, so keep the file names as they are.

### Code

| File | Description |
|---|---|
| `jetson_infer.py` | The standalone pipeline for one recording: resample → filter → z-score → mask → U-Net → splice → classifier. It prints the likelihood, prediction and timing for each condition. Options include `--missing`, `--compare` (FP32 vs FP16 vs INT8), `--model`, `--true` and `--benchmark`. It also runs on a PC. |
| `quant_benchmark.py` | Compares the non-quantised, FP32, FP16 and INT8 models on the frozen fold-10 set at every damage level. It writes `quantisation_results_<device>.csv`. |
| `ecg_gui.py` | An animated GUI (loading → reconstruction → diagnosis) that saves `results/gui_<timestamp>.png` |
| `record_and_diagnose.py` | Captures 10 s of single-lead ECG from the AD8232 through the Arduino, saves it as WFDB (`test_record`), reconstructs the other 11 leads and diagnoses. `--simulate` runs it without hardware. |
| `ad8232_ecg/ad8232_ecg.ino` | The Arduino sketch: AD8232 capture at 500 Hz, streamed over USB serial with lead-off detection |
| `run_benchmark.sh`, `run_gui.sh`, `run_test_record.sh` | Bash wrappers that log their output to `results/` |

### Models and data

| File | Size | Description |
|---|---|---|
| `ecg_deploy.pt` | 40 MB | The non-quantised bundle: U-Net + classifier, normalisation statistics, decision thresholds, class names and filter settings (run `sweep_v1_best`) |
| `ecg_fp32.pt`, `ecg_fp16.pt`, `ecg_int8.pt` | 40 / 20 / 15 MB | The exported precision levels of the same model. INT8 uses PyTorch post-training quantisation and runs on the CPU only. |
| `calib_inputs.npy` | 46 MB | The training ECGs used to calibrate INT8 |
| `test_package/test_x.npy`, `test_meta.npz` | 256 MB | The frozen fold-10 test set (1,118 records) with the exact masks used in the notebook, so the PC and the Jetson are scored on identical inputs |
| `test_record.hea` / `.dat` | 0.1 MB | The demo recording: PTB-XL `ecg_id` 160 (fold 10, label STTC) |
| `quantisation_results_pc.csv` | — | The quantisation benchmark on the PC |

Decision thresholds stored in the bundle, tuned on validation data: NORM 37%, MI 25%, STTC 44%, CD 35%, HYP 19%.

### Quantisation results

Fold 10, 1,118 records. Macro AUROC:

| Model | PC: 0 missing | PC: 6 missing | PC: 11 missing | Jetson: 0 missing | Jetson: 6 missing | Jetson: 11 missing |
|---|---|---|---|---|---|---|
| Non-quantised | 0.9204 | 0.9127 | 0.8085 | 0.9204 | 0.9126 | 0.8085 |
| FP32 | 0.9204 | 0.9127 | 0.8085 | 0.9204 | 0.9126 | 0.8085 |
| FP16 | 0.9204 | 0.9126 | 0.8085 | 0.9204 | 0.9126 | 0.8086 |
| INT8 | 0.9201 | 0.8957 | 0.6144 | 0.9201 | 0.8956 | 0.6141 |

Speed and size. "Per recording" is the median time for one record on its own; "full test" is all 1,118 records at all 12 damage levels.

| Model | Size | PC: per recording | Jetson: per recording | Jetson: full test | Jetson device |
|---|---|---|---|---|---|
| Non-quantised | 39.6 MB | 5.8 ms | 17.7 ms | 71.7 s | GPU |
| FP32 | 39.6 MB | 5.6 ms | 17.7 ms | 71.4 s | GPU |
| FP16 | 19.8 MB | 4.9 ms | 18.5 ms | 53.1 s | GPU |
| INT8 | 15.4 MB | 26.4 ms (CPU) | 1,063 ms | 13,399 s | CPU |

FP16 halves the model size with no loss of accuracy, so it's the recommended deployment precision. INT8 runs on the CPU in PyTorch and loses accuracy as more leads go missing. On the Jetson GPU, INT8 would need TensorRT.

**Where the Jetson figures come from.** They were transcribed from the terminal screenshot `results/Screenshot from 2026-10-17 14-36-13.png` (full 1,118-record run). The CSV and log files from that run weren't kept. The full per-damage-level AUROC and F1 table appears in the same screenshot, and `Screenshot from 2026-10-17 14-35-11.png` shows a quick 50-record check.

### `results/`: demo media

| File | Content |
|---|---|
| `gui_20261021_*.png` (5) | GUI output: recorded and reconstructed leads with likelihood bars, for different missing-lead combinations and precisions |
| `demo.gif` | Animated GUI demo |
| `sensor_demo.mkv` | Video of the live AD8232 capture and diagnosis |
| `simplescreenrecorder-2026-10-21_*.mkv` (2) | Screen recordings of the system running on the Jetson |
| `Screenshot from 2026-10-17 14-35-11.png` | Jetson quantisation benchmark, 50 records |
| `Screenshot from 2026-10-17 14-36-13.png` | Jetson quantisation benchmark, full test set (source of the table above) |
| `Screenshot from 2026-10-17 18-45-12.png` | Single-record test of FP32, FP16 and INT8 side by side on `test_record` (Jetson run time: 45.7 / 29.1 / 1,258 ms) |
| `Screenshot from 2026-10-17 18-45-34.png` | Single-record FP16 test checked against the true label (5/5 conditions correct) |

---

## 7. Reproducing the results

1. Install the requirements (§2) and download PTB-XL (§3).
2. Open `project.ipynb` from the repository folder and run sections 1.0–15.0.
3. Run sections 20.0 (classifier) and 25.0 (thresholds).
4. Either retrain the U-Net (16.0, then 27.0 for the sweep), **or** load `checkpoints/unet_sweep_v1_best.pt` into `model`.
5. Run 26.0. This reproduces `benchmark_by_damage[_perclass]_sweep_v1_best.csv`.
6. Run 28.0 → 28.1 → 29.0 to rebuild the files in `jetson/` and `quantisation_results_pc.csv`. Run 29.0 only while the final model is loaded, because it rewrites `ecg_deploy.pt`.
7. On the Jetson: `./run_benchmark.sh`, `./run_test_record.sh --compare` and `./run_gui.sh` (see `jetson/README.md`).

Validation and test masks use fixed seeds (`VAL_SEED = 1234`, test `SEED = 42`). The random seed for training wasn't fixed, so retrained models will differ slightly. The `qrs_only` / `qrs_only_run2` pair shows how much.

---

## 8. Citations

- Wagner, P. *et al.* PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data* **7**, 154 (2020).
- Wagner, P. *et al.* PTB-XL, a large publicly available electrocardiography dataset (version 1.0.1). *PhysioNet* (2020). <https://physionet.org/content/ptb-xl/1.0.1/>
- Goldberger, A. L. *et al.* PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* **101**(23), e215–e220 (2000).
- Strodthoff, N. *et al.* Deep learning for ECG analysis: benchmarks and insights from PTB-XL. *IEEE Journal of Biomedical and Health Informatics* **25**(5), 1519–1528 (2021). This paper is the source of the ResNet1D-Wang classifier and the superclass benchmark set-up.

---

