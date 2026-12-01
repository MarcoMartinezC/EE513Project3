# Self-supervised denoising of fluorescence microscopy

EE 513 Project 3, Track C. A Noise2Noise denoiser for single raw confocal frames, compared with tuned
BM3D and non-local means, scored against the average of other frames of the same field of view.

*Work in progress: results, the pipeline diagram and the before/after images are added as each stage runs.*

## Data

The [Fluorescence Microscopy Denoising (FMD) dataset](https://github.com/yinhaoz/denoising-fluorescence)
(Zhang et al., CVPR 2019), the five confocal configurations only: BPAE cells in three channels,
zebrafish, and mouse brain. Each has 20 fields of view with 50 raw 8-bit frames of 512 × 512.
The dataset is not in this repository (3.2 GB).

**Download.** The authors' `download_dataset.sh` no longer works, because Google Drive now answers its
requests with a web page. Use `scripts/download_confocal.sh`, which fetches the same archives with
`gdown`, then point the scripts at the resulting folder with `--data` or `FMD_ROOT`.

**Checked properties** (`scripts/check_clipping.py`):

- frames are 8-bit, using all 255 levels;
- no pixel is 0; 30 to 47 percent of pixels in three configurations read exactly 3, the reading of a
  pixel that caught no photon, so 3 DN is subtracted as the black level;
- under 0.04 percent of pixels reach 255 in every field except zebrafish field 9 (2.7 percent), which
  is left out of training. Pixels saturated in any frame are left out of every score.

**Split, by field of view, never by frame or patch.** The same field numbers in every configuration:

| use | fields |
|---|---|
| training the network, fitting the noise model | 1 to 14 (zebrafish 9 excluded) |
| tuning every method's settings | 15, 16 |
| reported numbers | 17 to 20 |

The code enforces this: every step that trains or tunes calls `data.require_split`, which refuses a
test field (and a test checks it).

## Reference

Frame *k* of a field is scored against the mean of the other 49 frames of that field, so the
reference's noise is independent of the input. That reference still has residual noise, which adds to
every method's measured error. `psnr_corrected` subtracts its predicted size using the noise model;
on synthetic data with a known clean image it agrees with the true PSNR to within 0.1 dB, where the
uncorrected score is about 0.6 dB low (`tests/test_core.py`).

## Reproduce

```
pip install -r requirements.txt          # or use the course environment
python -m pytest                         # 27 tests, a few seconds
python scripts/fit_noise_model.py --data path/to/dataset
python scripts/run_baselines.py   --data path/to/dataset
for s in 1 2 3; do python scripts/train_n2n.py --data path/to/dataset --seed $s; done
python scripts/evaluate_n2n.py    --data path/to/dataset --seeds 1 2 3
python scripts/report.py                 # the results table
python scripts/check_fabrication.py --data path/to/dataset   # spots, two draws, background
```

## Fabrication checks

PSNR can rise while a measurement fails, so every method is also scored on what a microscopist
measures: spots. A fixed Laplacian-of-Gaussian detector, its threshold set per configuration from the
tuning fields' references and then frozen, finds spots in the reference and in each output. Reported:
the fraction of reference spots recovered, the spots reported that the reference lacks (and how many
of those lie in empty background), and the median brightness of the reference spots in the output.
Two frames of the same field, denoised separately, show where a method's output depends on the noise
(lecture 12). Background regions, where the right answer is flat, show invented texture.

## Method

Noise2Noise (Lehtinen et al., 2018): lecture 11's small U-Net (466k parameters), trained to map one
raw frame of a training field to another raw frame of the same field, with squared error. The noise
in two frames is independent and averages to the signal, so the network learns the clean image
without ever seeing one. One model serves all five configurations. Its weights are chosen by PSNR on
the tuning fields; the test fields are loaded only by `scripts/evaluate_n2n.py`. Three seeds are
trained, and a difference smaller than their spread is not claimed.

## Results

*To be filled in.*
