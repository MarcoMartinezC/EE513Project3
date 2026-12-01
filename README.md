# Self-supervised denoising of confocal fluorescence microscopy

EE 513 Project 3, Track C. A Noise2Noise U-Net denoises single raw confocal frames without ever
seeing a clean image, and is compared with tuned BM3D and non-local means against the average of the
other frames of the same field of view.

**Result.** On 20 held-out fields of view, the network improves PSNR over tuned BM3D by
**0.22 dB (95% CI 0.13 to 0.29)**, with a seed-to-seed spread of 0.01 to 0.03 dB. It wins in all five
samples, most on the noisiest (mouse brain +0.38 dB, zebrafish +0.26 dB). It guesses from the noise no
more than BM3D does, and it runs as a 1.9 MB ONNX model on the CPU.

![Before and after: one raw frame and the network's output](figures/before_after.png)

*One raw frame of a held-out field (left) and the exported network's output (right), same contrast.*

## Try it (no dataset needed)

```
pip install -r requirements.txt
python denoise_fmd.py samples/raw demo --reference samples/reference
```

`samples/raw` holds frame 0 of test field 19 of each sample (3.5 MB with references); the tool
denoises every frame in a folder with onnxruntime alone, writes the results to `demo/`, and prints
each frame's PSNR before and after against the mean of the other 49 frames. Add
`--model deploy/n2n_int8.onnx` for the 8-bit model.

## Pipeline

```mermaid
flowchart LR
    A["FMD confocal raw frames<br/>5 samples × 20 fields × 50 frames"] --> S{"split by<br/>field of view"}
    S -->|"fields 1–14"| N["noise model<br/>var = g · mean"]
    S -->|"fields 1–14"| T["Noise2Noise training<br/>frame i → frame j"]
    S -->|"fields 15–16"| U["tuning: BM3D and NLM settings,<br/>network checkpoint, spot threshold"]
    S -->|"fields 17–20"| E["test: frame k against<br/>mean of the other 49"]
    N --> B["Anscombe → BM3D / NLM<br/>→ unbiased inverse"]
    T --> M["U-Net, 466k weights"]
    M --> X["ONNX → onnxruntime<br/>denoise_fmd.py"]
    B --> E
    M --> E
    U --> E
    E --> R["PSNR, SSIM, spot F1,<br/>two noise draws, background"]
```

## Results

PSNR (dB) against the leave-one-out reference, mean ± sd over the 4 test fields of each sample;
the network averaged over 3 seeds; the last column is the paired difference on the same fields, and
the last row pools all 20 fields with a bootstrap 95% interval.

| sample | noisy | NLM | BM3D | Noise2Noise | N2N − BM3D |
|---|---|---|---|---|---|
| BPAE nuclei | 33.02 ± 1.12 | 38.31 ± 1.35 | 38.94 ± 1.58 | 39.08 ± 1.62 | +0.14 ± 0.09 |
| BPAE actin | 28.37 ± 0.49 | 32.52 ± 0.47 | 33.28 ± 0.45 | 33.40 ± 0.50 | +0.12 ± 0.13 |
| BPAE mitochondria | 33.10 ± 0.83 | 37.28 ± 1.91 | 37.79 ± 1.35 | 37.99 ± 1.01 | +0.20 ± 0.35 |
| Zebrafish | 25.79 ± 2.74 | 35.26 ± 3.66 | 36.80 ± 3.46 | 37.06 ± 3.40 | +0.26 ± 0.09 |
| Mouse brain | 29.38 ± 0.25 | 37.13 ± 0.86 | 38.45 ± 0.82 | 38.82 ± 0.79 | +0.38 ± 0.03 |
| **all 20 fields** | 29.93 ± 3.14 | 36.10 ± 2.74 | 37.05 ± 2.65 | 37.27 ± 2.65 | **+0.22 [+0.13, +0.29]** |

With the reference's own residual noise subtracted (`report.py --corrected`) the pooled gain is
+0.26 dB [+0.16, +0.34]; SSIM gains +0.003 [+0.002, +0.005]. Spot detection, the two-draw test and the
failure crops are in `figures/` and the report.

**Speed**, one 512 × 512 frame on an Apple M4 MacBook Pro, mean ± sd of 10 runs after a discarded
warm-up (`scripts/export_onnx.py`, `results/deploy.json`): the exported network takes 76.3 ± 0.6 ms
with onnxruntime on the CPU (8-bit: 54.6 ± 2.1 ms, costing 0.10 dB), against 1,747.6 ± 13.1 ms for
BM3D on the same CPU.

## Data

The [Fluorescence Microscopy Denoising (FMD) dataset](https://github.com/yinhaoz/denoising-fluorescence)
(Zhang et al., CVPR 2019), the five confocal configurations only: BPAE cells in three channels,
zebrafish, and mouse brain. Each has 20 fields of view with 50 raw 8-bit frames of 512 × 512.
The dataset is not in this repository (3.2 GB).

**Download.** The authors' `download_dataset.sh` no longer works, because Google Drive now answers its
requests with a web page. `scripts/download_confocal.sh` fetches the same archives with `gdown`.
Point the scripts at the resulting folder with `--data` or `FMD_ROOT`.

**Checked properties** (`scripts/check_clipping.py`, `scripts/fit_noise_model.py`):

- frames are 8-bit, using all 255 levels;
- no pixel is 0; 30 to 47 percent of pixels in three samples read exactly 3, the reading of a pixel
  that caught no photon, so 3 DN is subtracted as the black level;
- under 0.04 percent of pixels reach 255 in every field except zebrafish field 9 (2.7 percent), which
  is left out of training; pixels saturated in any frame are left out of every score;
- the variance of each pixel over its 50 frames is a straight line in its mean, with gains of 4 to 5
  DN per photon (zebrafish 21.8): photon noise, with negligible read noise.

**Split, by field of view, never by frame or patch.** The same field numbers in every sample:

| use | fields |
|---|---|
| training the network, fitting the noise model | 1 to 14 (zebrafish 9 excluded) |
| tuning every method's settings | 15, 16 |
| reported numbers | 17 to 20 |

Every step that trains or tunes calls `data.require_split`, which refuses a test field; a test
checks it.

## Method

**Noise2Noise** (Lehtinen et al., 2018): lecture 11's small U-Net (465,953 weights), trained to map
one raw frame of a training field to another raw frame of the same field, with squared error. The noise
in two frames is independent and averages to the signal, so the network learns the clean image without
seeing one. One model serves all five samples, with no noise model. 20,000 steps of 16 crops of
128 × 128, about 34 minutes per seed on an Apple M4 GPU; weights chosen on the tuning fields.

**Baselines:** BM3D and non-local means after the generalized Anscombe transform, with the unbiased
inverse of Mäkitalo and Foi, settings tuned per sample on the tuning fields.

## Reference and scores

Frame *k* of a field is scored against the mean of the other 49 frames, so the reference's noise is
independent of the input. Its residual noise still adds to every method's measured error;
`psnr_corrected` subtracts its predicted size using the noise model, and on synthetic data with a
known clean image agrees with the true PSNR to within 0.1 dB, where the uncorrected score is about
0.6 dB low (`tests/test_core.py`).

## Fabrication checks

PSNR can rise while a measurement fails, so every method is also checked for erased and invented
structure (`scripts/check_fabrication.py`, `scripts/spot_report.py`, `scripts/failure_crops.py`):

- **Spots.** A fixed Laplacian-of-Gaussian detector. A reference spot counts only if it also appears
  in two independent half-references (the other frames split in two), and each sample's threshold is
  the lowest at which the halves agree on 90 percent of detections, on the tuning fields. Samples where
  the halves never agree have no reproducible spots and are excluded, with the reason printed.
- **Two noise draws.** Frames 0 and 1 of a field, denoised separately: where they disagree, the output
  depended on the noise.
- **Background.** Where the reference has no fluorescence the right answer is flat.
- **Failure crops.** The test fields where the network is worst against BM3D, and the 64 × 64 window in
  each where its error exceeds BM3D's most, at full resolution.

## Reproduce everything

```
pip install -r requirements.txt
python -m pytest                                    # 32 tests, about 10 seconds
python scripts/fit_noise_model.py --data $DATA
python scripts/run_baselines.py   --data $DATA
for s in 1 2 3; do python scripts/train_n2n.py --data $DATA --seed $s; done
python scripts/evaluate_n2n.py    --data $DATA --seeds 1 2 3
python scripts/report.py                            # the results table
python scripts/check_fabrication.py --data $DATA    # spots, two draws, background
python scripts/spot_report.py
python scripts/failure_crops.py   --data $DATA
python scripts/export_onnx.py     --data $DATA      # ONNX, 8-bit, timing
python scripts/make_samples.py    --data $DATA      # the committed samples
```

## Layout

| path | what |
|---|---|
| `fmd_denoise/` | data and split, noise model and Anscombe transform, baselines, network, scores, spots, export |
| `scripts/` | each step above, in order |
| `denoise_fmd.py` | the deployed tool: a folder of raw frames in, denoised frames out, onnxruntime only |
| `deploy/` | the exported models, 32-bit (1.9 MB) and 8-bit (0.5 MB) |
| `samples/` | frame 0 of test field 19 of each sample, and its reference |
| `results/`, `figures/` | every number and figure in the report |
| `tests/` | 32 tests, on synthetic data with a known answer |
