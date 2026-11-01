# Image Mosaicking

A Python/OpenCV project that builds panoramas from overlapping images and an aerial mosaic from sampled video frames. It demonstrates feature detection and matching, RANSAC-based transform estimation, image warping, exposure compensation, and image blending.

## Requirements

- Python 3.12 (the version noted in `requirements.txt`)
- pip

## Setup

From the project root, create and activate a virtual environment, then install the pinned dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The project was tested with Python 3.12. Check your interpreter with `python3 --version` before creating the environment. After activation, `python` refers to the virtual environment's interpreter.

The project uses `opencv-python-headless`; do not install another OpenCV wheel alongside it.

## Input data

The pipeline expects the following directories beneath the data root:

```text
data/
├── data_1/   # At least two overlapping images
├── data_2/   # At least three overlapping images
└── data_3/   # A video (MP4, MOV, AVI, MKV, or M4V)
```

Image files can be JPG, JPEG, PNG, BMP, TIF, or TIFF. The included `data/` directory contains sample datasets. Images are processed in sorted filename order; the pipeline uses the first two images in `data_1` and the first three in `data_2`.

## Run

With the virtual environment activated, run the complete pipeline from the project root:

```bash
python stitcher_pipeline.py
```

Optional command-line arguments:

```bash
python stitcher_pipeline.py --data_dir data --out_dir outputs --frame_step 10
```

| Argument       | Default   | Description                                                                                                       |
| -------------- | --------- | ----------------------------------------------------------------------------------------------------------------- |
| `--data_dir`   | `data`    | Root directory containing `data_1`, `data_2`, and `data_3`                                                        |
| `--out_dir`    | `outputs` | Directory where mosaics and extracted-frame visuals are saved                                                     |
| `--frame_step` | `10`      | Initial interval for sampling video frames; long videos may use a larger interval to stay within the sample limit |

The video loader samples at most 60 frames, resizes sampled frames to at most 1280 pixels wide, and the keyframe selector reduces the frames used to build the video mosaic.

## Benchmarks

Five benchmarks run over the project's own datasets (`data/`), using the same downscaled images and video keyframes as the pipeline:

```
python benchmarking.py keyframes    # video keyframes: AKAZE homography vs optical flow (Lucas-Kanade, DIS)
python benchmarking.py features     # SIFT vs ORB vs AKAZE
python benchmarking.py matching     # brute force vs FLANN, ratio-test value, RANSAC options
python benchmarking.py blending     # overwrite vs feather vs multiband, with/without gain compensation
python benchmarking.py stitchers    # custom pipeline vs OpenCV Stitcher (PANORAMA and SCANS)
python benchmarking.py all          # everything
```

Note: running all benchmarks with the default of 5 runs on a Macbook Pro M3 typically takes 6-7 minutes.

| Option       | Default      | Description                                           |
| ------------ | ------------ | ----------------------------------------------------- |
| `--data-dir` | `data`       | Root directory containing `data_1`, `data_2`, `data_3` |
| `--out-dir`  | `benchmarks` | Directory the results are written to                  |
| `--runs`     | `5`          | Timed runs per measurement, after one warm-up run     |

Timings are the median of `--runs` runs, with min and max reported as the spread. Use `--runs 1` for a quick smoke test. Each benchmark prints its tables to the terminal and writes a `results.csv` and a `summary.md` that embeds its charts and images. The video (`data_3`) is used by the stitcher, matching and keyframe benchmarks. The keyframe benchmark compares the pipeline's keyframe filter with the optical-flow selectors in `flow_keyframes.py` (never used by the pipeline itself), reporting runtime, how many keyframes each picks, whether consecutive keyframes can still be linked and how much they overlap, and the mosaic built from each. The matching benchmark ends each comparison in a verdict (CLEAR, SMALL or MIXED) so it is clear whether a difference is worth acting on; it only benchmarks and never changes the pipeline's defaults. Plots need `matplotlib` (included in `requirements.txt`) and render headless.

The stitcher benchmark also registers each OpenCV output onto the custom output and writes matching close-ups, a difference map and SSIM. The results table has an **Images used** column because OpenCV silently drops frames that link weakly to the rest. `cv2.createStitcher` was removed in OpenCV 4, so the benchmark uses [`cv2.Stitcher_create`](https://docs.opencv.org/4.13.0/d2/d8d/classcv_1_1Stitcher.html).


## Output

The pipeline creates the output directory if needed and writes:

```text
outputs/
├── dataset1_final_panorama.png
├── dataset2_final_panorama.png
├── dataset3_extracted_frames/
├── dataset3_selected_keyframes_strip.png
└── dataset3_final_aerial_mosaic.png
```

The first two panoramas come from the still-image datasets. The video outputs include sampled frames, a strip showing the selected keyframes, and the final aerial mosaic.

Each benchmark run writes to its own timestamped folder (for example `benchmarks/blending/2026-10-28 205111/`), so runs on the same machine can be compared. `all` uses one timestamp for the three benchmarks.

```text
benchmarks/
├── feature_detection/<timestamp>/   # summary.md, results.csv, matches_*, keypoints_*, panorama_*, funnel, stage_time, speed_vs_reliability, consistency
├── matching/<timestamp>/            # summary.md (decisions box first), results.csv, flann_vs_bf, ratio_sweep, ransac_options
├── blending/<timestamp>/            # summary.md, results.csv, grid_*, seam_crops_*, diff_*, weights_*, metrics, seam_vs_sharpness, levels_sweep, levels_crops_*
└── stitchers/<timestamp>/           # summary.md, results.csv, runtime.png, coverage.png,
└── keyframes/<timestamp>/           # summary.md, results.csv, timeline.png, pairs.csv, overlap.png, mosaic_*.png, keyframes_*.png
                                     # dataset{1,2,3}_{custom,opencv_panorama,opencv_scans,comparison}.png,
                                     # dataset{1,2,3}_aligned_{diff,crops}_{opencv_panorama,opencv_scans}.png, dataset3_keyframes.png
```

Failed stitchers have no output file; the comparison image shows a placeholder and the status is recorded in the CSV.

## How it works

1. **Detect and match features** — Keypoints and descriptors from the pipeline's default detector (AKAZE, set by `DEFAULT_DETECTOR` in `stitcher_pipeline.py`; SIFT and ORB are also supported) are matched between images, with Lowe's ratio test filtering ambiguous matches.
2. **Estimate alignment** — RANSAC estimates a homography from the remaining correspondences. The video pipeline uses affine regularisation to reduce unstable projective distortion over long sequences.
3. **Warp to a shared canvas** — Image corners are projected to determine the panorama bounds, then each image is warped onto the common canvas.
4. **Adjust and blend** — The pipeline compensates for exposure differences and uses multiband blending to combine overlapping images.
5. **Process video** — Frames are sampled from the video, filtered to select keyframes, and stitched using the same mosaicking pipeline.

## Project structure

- `stitcher_pipeline.py` — command-line entry point and end-to-end dataset/video pipeline.
- `features.py` — feature detection, descriptor matching, and RANSAC transform estimation.
- `warping.py` — canvas geometry, image warping, exposure compensation, and blending.
- `media_io.py` — image/video discovery, loading, frame extraction, and keyframe-strip output.
- `benchmarking.py` — the feature-detection, blending, and custom-versus-OpenCV stitcher benchmarks.
- `flow_keyframes.py` - supporting file for benchmarking - an implementation for optical flow for video keyframe selection
- `index.html` — interactive walkthrough of the mosaicking pipeline with automatic or manual navigation.
