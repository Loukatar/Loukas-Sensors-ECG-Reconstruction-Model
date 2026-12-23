# v1.0: Trained models

This release holds the trained models for [Loukas-Sensors-ECG-Reconstruction-Model](https://github.com/Loukatar/Loukas-Sensors-ECG-Reconstruction-Model). It's the final system from the thesis: a mask-aware 1-D U-Net that reconstructs missing ECG leads (run `sweep_v1_best`), followed by a ResNet1D-Wang classifier that diagnoses the five PTB-XL superclasses (NORM, MI, STTC, CD, HYP).

The models are attached here rather than stored in the repository because each file is larger than GitHub's 25 MB upload limit for repository files.

## Files

| File | Size | Precision | Runs on | Use it for |
|---|---|---|---|---|
| `ecg_deploy.pt` | 39.6 MB | FP32, non-quantised | GPU or CPU | **The reference model.** The notebook loads its final weights from this file. |
| `ecg_fp32.pt` | 39.6 MB | FP32, exported | GPU or CPU | The exported 32-bit model |
| `ecg_fp16.pt` | 19.8 MB | FP16 | GPU | **Recommended for deployment:** half the size, same accuracy |
| `ecg_int8.pt` | 15.4 MB | INT8, post-training quantisation | CPU only | Smallest file. Loses accuracy as more leads go missing. |

Each file is self-contained. It holds the U-Net, the classifier, the per-lead normalisation statistics, the decision thresholds (NORM 37%, MI 25%, STTC 44%, CD 35%, HYP 19%), the class names and the filter settings (0.5–40 Hz band-pass and 50 Hz notch).

`ecg_deploy.pt` also contains the final weights for the notebook. Its `unet_state` is the final U-Net (the winner of the hyperparameter sweep, best epoch 93 of 100), and its `clf_state` is the final classifier.

## Installation

Download the files and put them in the repository's `jetson/` folder, next to `jetson_infer.py`. The scripts find the files by name, so don't rename them.

```bash
git clone https://github.com/Loukatar/Loukas-Sensors-ECG-Reconstruction-Model.git
cd Loukas-Sensors-ECG-Reconstruction-Model/jetson
for f in ecg_deploy.pt ecg_fp32.pt ecg_fp16.pt ecg_int8.pt; do
  wget https://github.com/Loukatar/Loukas-Sensors-ECG-Reconstruction-Model/releases/download/v1.0/$f
done
```

You only need the files you'll use. For example, `ecg_fp16.pt` alone is enough to run the demo on a GPU, and `ecg_deploy.pt` alone is enough for the notebook.

## Quick test

```bash
cd jetson
python3 jetson_infer.py --true STTC          # diagnose the demo recording (PTB-XL ecg_id 160)
python3 jetson_infer.py --compare            # FP32 vs FP16 vs INT8 side by side
python3 jetson_infer.py --model ecg_fp16.pt  # run one model
```

To load the final weights in `project.ipynb`, run sections 1.0–15.0 first, then:

```python
bundle = torch.load("jetson/ecg_deploy.pt", map_location=device, weights_only=False)
model.load_state_dict(bundle["unet_state"])   # final U-Net
clf.load_state_dict(bundle["clf_state"])      # final classifier
```

## Performance

PTB-XL fold 10 (1,118 records), macro AUROC by number of missing leads:

| Model | 0 missing | 6 missing | 11 missing | Jetson Orin Nano, per recording |
|---|---|---|---|---|
| Non-quantised (`ecg_deploy.pt`) | 0.9204 | 0.9126 | 0.8085 | 17.7 ms (GPU) |
| FP32 | 0.9204 | 0.9126 | 0.8085 | 17.7 ms (GPU) |
| FP16 | 0.9204 | 0.9126 | 0.8086 | 18.5 ms (GPU) |
| INT8 | 0.9201 | 0.8956 | 0.6141 | 1,063 ms (CPU) |

The AUROC figures are from the Jetson run; the PC gives the same results to within 0.0003. The repository's [README](https://github.com/Loukatar/Loukas-Sensors-ECG-Reconstruction-Model#readme) has the full results.

## Requirements

- **PyTorch 2.x.** The models were made with PyTorch 2.9.1 on the PC and tested with 2.14.1 on the Jetson. The INT8 file is TorchScript.
- numpy, scipy and wfdb.
- On the Jetson: NVIDIA's PyTorch wheel for your JetPack version.

## Checksums (SHA-256)

To check a download: `sha256sum ecg_*.pt` on Linux, or `Get-FileHash ecg_*.pt` in PowerShell.

```
675073a483bcb27bca307dfbb97c3d5b601b9b7cac9f8b0fa4205de2faca58fb  ecg_deploy.pt
61db4f9d9f66997ca4bfc164db9b5ffe32623fe55f4583f8be24b4363fc4acc5  ecg_fp32.pt
7e50f49833030109aa3f688c0616151a512e0472dd6eed2f781f3a91c802e239  ecg_fp16.pt
1f0dffba6ba03666c03a8ff77eeeb1b7d8e7c7adb3c20f6ded31181d00a26ce7  ecg_int8.pt
```

## Data and licence

The models were trained on **PTB-XL v1.0.1** (Wagner et al., 2020, *Scientific Data* 7, 154), available from [PhysioNet](https://physionet.org/content/ptb-xl/1.0.1/) under the CC BY 4.0 licence. They were trained and evaluated on a subset (the first 10,000 labelled records) with the official folds: 1–8 for training, 9 for validation and 10 for testing.

> These models are a research project and are not a medical device. Don't use them for clinical decisions.
