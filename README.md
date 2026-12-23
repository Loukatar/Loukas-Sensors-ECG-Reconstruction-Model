[# ECG Diagnosis on the NVIDIA Jetson Orin Nano

The script reads **one 10-second, 12-lead recording** from a file named **`test`**. The file is in the same WFDB format as PTB-XL: `test.hea` (header) plus `test.dat` (signal).

For each condition, it reports:
- the **likelihood**
- a **prediction**: PRESENT or absent, using a threshold tuned on validation data
- whether the prediction is **correct**, when you supply the true diagnosis
- the **run time**

The conditions are:

| Code | Condition |
|---|---|
| NORM | Normal ECG |
| MI | Myocardial infarction |
| STTC | ST/T change |
| CD | Conduction disturbance |
| HYP | Hypertrophy |

Everything here is produced by **sections 28.0, 28.1 and 29.0** of `project.ipynb`. Copy the whole folder to the Jetson.

| File | What it is |
|---|---|
| `ecg_deploy.pt` | The **non-quantised** model as trained (U-Net + classifier), with normalisation, condition names, thresholds and the filter settings. The filter is included only if the models were trained on filtered signals. |
| `ecg_fp32.pt`, `ecg_fp16.pt`, `ecg_int8.pt` | The **exported precision levels** (28.0). Each is self-contained and runs like the non-quantised model. |
| `jetson_infer.py` | Tests one recording |
| `quant_benchmark.py` + `test_package/` | The benchmark (28.1) and the frozen fold-10 test set it runs on |
| `test.hea`, `test.dat` | The recording to test. For now it's one PTB-XL fold-10 record, written by 29.0. |
| `calib_inputs.npy` | The data INT8 was calibrated on (training ECGs) |
| `quantisation_results_pc.csv` | The PC's benchmark results |

## Set up (once)

- Flash or update **JetPack**.
- Install **NVIDIA's PyTorch wheel for your JetPack version**.
- Install the other packages:

```bash
pip3 install numpy scipy wfdb
```

## Run

```bash
python3 jetson_infer.py                       # test the recording in ./test
python3 jetson_infer.py --true STTC           # ... and check it against the known diagnosis
python3 jetson_infer.py --missing V1,V2       # treat some leads as missing
python3 jetson_infer.py --model ecg_int8.pt   # run an exported model (ecg_fp32 / fp16 / int8.pt)
python3 jetson_infer.py --compare             # FP32 vs FP16 vs INT8 side by side
python3 jetson_infer.py --input other_record   # a different WFDB record (or .npy / .csv)
python3 jetson_infer.py --benchmark           # run time over 50 recordings
```

**To test a new recording,** replace `test.hea` and `test.dat` with it, in the same format as PTB-XL. The sampling rate is read from the header, and the script resamples to 500 Hz if needed.

**Example output:**

```
==============================================================================
  ECG TEST: test
==============================================================================
  Recording       10.0 s at 500 Hz, 12 leads
  Missing leads   none
  True diagnosis  STTC

  Condition                     Threshold  FP32 likelihood  Prediction    Actual
  NORM  Normal ECG                    49%             6.2%    absent ✓    absent
  MI    Myocardial infarction         23%             9.7%    absent ✓    absent
  STTC  ST/T change                   43%            84.5%   PRESENT ✓   PRESENT
  CD    Conduction disturbance        15%             4.1%    absent ✓    absent
  HYP   Hypertrophy                   39%             2.5%    absent ✓    absent

  FP32: predicted STTC  ->  CORRECT (5/5 conditions right)
      run time 14.8 ms  (preprocessing 2.7 | reconstruction 9.2 | classification 2.9)  on cuda
==============================================================================
```

**How to read it:**
- **Likelihoods are independent per condition.** A recording can show several conditions, so they need not add up to 100%.
- **INT8** runs on the CPU in PyTorch. FP16 gives the same results as FP32.

## Benchmark: Non-quantised vs FP32 vs FP16 vs INT8

This is the same test as notebook section 28.1, on the same frozen fold-10 test set with the same masks, at **every damage level (0–11 missing leads)**. For each of the 4 models it reports:
- **Macro AUROC** at each damage level
- **Macro F1** at each damage level
- **The time to run the whole test**, plus the time per recording
- **Size on disk**

```bash
pip3 install scikit-learn pandas               # once, in addition to the packages above
python3 quant_benchmark.py                     # full test set (all 1118 recordings)
python3 quant_benchmark.py --limit 200         # quicker run
python3 quant_benchmark.py --models FP16,INT8  # only some models
```

**Output:** it writes `quantisation_results_jetson.csv`. Compare it with `quantisation_results_pc.csv` from the PC.

**Notes:**
- **Use the full test set for AUROC/F1 you can compare with the PC.** `--limit` uses fewer recordings.
- **If a model can't run** on the Jetson, for example INT8 kernels missing from its PyTorch version, it's reported as unavailable and the others still run.
](url)
