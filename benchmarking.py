"""
Feature Detection, Blending, and Stitcher Benchmarking
---
This module runs five benchmarks over the project's datasets and writes the
results (CSV, charts, images and a markdown summary) to a benchmarks folder:

  features   SIFT vs ORB vs AKAZE on real image pairs
  blending   overwrite vs feather vs multiband blending on identical warped inputs
  matching   brute force vs FLANN, the ratio-test value and RANSAC options
  stitchers  the custom pipeline vs OpenCV's Stitcher (PANORAMA and SCANS modes)
  keyframes  video keyframe selection: AKAZE homography vs optical flow (Lucas-Kanade, DIS)

The algorithms under test live in features.py, warping.py and stitcher_pipeline.py;
this file holds the harness: datasets, timing, metrics, charts and reports.
"""

import argparse
import contextlib
import csv
import dataclasses
import datetime
import io
import math
import os
import platform
import subprocess
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")  # Headless: render straight to files
import matplotlib.pyplot as plt
import numpy as np

import features
import flow_keyframes
import stitcher_pipeline
import warping
from media_io import find_video_file, load_images_from_folder, load_video, resize_image, save_keyframe_strip_visual

DETECTORS = ("SIFT", "ORB", "AKAZE")
BLEND_METHODS = ("overwrite", "feather", "multiband")
MASK_METHODS = ("multiband_soft", "multiband_hard")  # Multiband with soft (feather-like) vs hard (Voronoi) partition weights
OPENCV_MODES = {"opencv_panorama": cv2.Stitcher_PANORAMA, "opencv_scans": cv2.Stitcher_SCANS}
OPENCV_STATUS_NAMES = {
    cv2.Stitcher_OK: "OK",
    cv2.Stitcher_ERR_NEED_MORE_IMGS: "ERR_NEED_MORE_IMGS",
    cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "ERR_HOMOGRAPHY_EST_FAIL",
    cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: "ERR_CAMERA_PARAMS_ADJUST_FAIL",
}

FEATURE_BUDGETS = (500, 1000, 3000)
DEFAULT_BUDGET = 3000
MIN_INLIERS = stitcher_pipeline.MIN_INLIERS_FOR_RELIABLE_MATCH
COVERAGE_GRID = 8
VIDEO_FRAME_STEP = 10
MIN_PYRAMID_LEVEL_SIZE = 8  # Multiband level sweep stops when the smallest level would be shorter than this
CROP_SIZE = 256
SEAM_RADIUS = 3  # Seam line is dilated by this many pixels
STRIP_RADIUS = 10  # Exposure-step strips sit between SEAM_RADIUS and this distance from the seam
ALIGN_MAX_WIDTH = 2000  # Mosaics are downscaled to this width before being registered to each other
SHARPNESS_COMPARE_WIDTH = 1600

# One colour per detector / method / stitcher, shared by every chart (Okabe-Ito palette)
COLOURS = {
    "SIFT": "#0072B2", "ORB": "#E69F00", "AKAZE": "#009E73",
    "overwrite": "#D55E00", "feather": "#CC79A7", "multiband": "#0072B2",
    "custom": "#0072B2", "opencv_panorama": "#E69F00", "opencv_scans": "#009E73",
}
GREEN, RED = (60, 200, 60), (60, 60, 230)  # BGR


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkDataset:
    name: str
    images: List[np.ndarray]
    pipeline_kwargs: dict = field(default_factory=dict)  # Extra mosaic_images settings the pipeline uses for it
    is_video: bool = False


# The still-image datasets, loaded exactly as the pipeline sees them (downscaled to 1600px wide).
def load_image_datasets(data_dir: str) -> List[BenchmarkDataset]:
    datasets = []
    for spec in stitcher_pipeline.IMAGE_DATASETS:
        images = load_images_from_folder(os.path.join(data_dir, spec.folder))
        if len(images) < spec.num_images:
            print(f"[Datasets] Skipping {spec.folder}: found {len(images)} images, need {spec.num_images}")
            continue
        datasets.append(BenchmarkDataset(spec.folder.replace("data_", "dataset"), images[:spec.num_images]))
    return datasets


# Video keyframes selected with the pipeline's own settings, so every stitcher receives identical inputs.
def load_video_dataset(data_dir: str) -> BenchmarkDataset:
    frames = load_video(
        os.path.join(data_dir, "data_3"),
        frame_step=VIDEO_FRAME_STEP,
        max_frames=stitcher_pipeline.VIDEO_MAX_FRAMES,
        max_width=stitcher_pipeline.VIDEO_MAX_WIDTH
    )
    keyframes = stitcher_pipeline.perform_optical_displacement_filter(
        frames, method=stitcher_pipeline.DEFAULT_DETECTOR,
        min_displacement_ratio=stitcher_pipeline.VIDEO_KEYFRAME_MIN_DISPLACEMENT_RATIO
    )
    return BenchmarkDataset(
        "dataset3", keyframes,
        pipeline_kwargs={"anchor_mode": "center", "affine_regularization": True}, is_video=True
    )


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

@dataclass
class Timing:
    median_ms: float
    min_ms: float
    max_ms: float


def timing_from_samples(samples_ms: Sequence[float]) -> Timing:
    return Timing(float(np.median(samples_ms)), float(np.min(samples_ms)), float(np.max(samples_ms)))


# One warm-up call (OpenCV lazily initialises OpenCL and its thread pools), then `runs` timed calls.
def measure(fn: Callable, runs: int):
    result = fn()
    samples = []
    for _ in range(max(1, runs)):
        started = time.perf_counter()
        result = fn()
        samples.append((time.perf_counter() - started) * 1000.0)
    return result, timing_from_samples(samples)


# ---------------------------------------------------------------------------
# Output: CSV, markdown, tables
# ---------------------------------------------------------------------------

def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def write_csv(path: str, rows: Sequence) -> None:
    if not rows:
        return
    dicts = [dataclasses.asdict(row) for row in rows]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dicts[0].keys()))
        writer.writeheader()
        writer.writerows(dicts)


def save_image(path: str, img: np.ndarray) -> str:
    if not cv2.imwrite(path, img):
        raise IOError(f"Could not write image: {path}")
    return path


def save_figure(fig, path: str) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def fmt(value, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (float, np.floating)):
        return f"{value:.{digits}f}" if np.isfinite(value) else "n/a"
    return str(value)


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def print_table(title: str, headers: Sequence[str], rows: Sequence[Sequence]) -> None:
    cells = [[str(c) for c in row] for row in rows]
    widths = [max(len(h), *(len(r[i]) for r in cells)) if cells else len(h) for i, h in enumerate(headers)]
    print(f"\n{title}")
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    for row in cells:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)))


def markdown_image(summary_dir: str, image_path: str, alt: str = "") -> str:
    return f"![{alt or os.path.basename(image_path)}]({os.path.relpath(image_path, summary_dir)})"


def cpu_description() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or platform.machine()


def environment_block(runs: int) -> str:
    return markdown_table(["Setting", "Value"], [
        ["OpenCV", cv2.__version__],
        ["cv2.getNumThreads()", cv2.getNumThreads()],
        ["CPU", cpu_description()],
        ["Timing runs (`--runs`)", f"{runs} (median after one warm-up; min/max reported as spread)"],
        ["Date", datetime.date.today().isoformat()],
    ])


def write_summary(path: str, title: str, sections: Sequence[Tuple[str, str]], runs: int) -> None:
    parts = [f"# {title}", ""]
    for heading, body in sections:
        parts += [f"## {heading}", "", body.strip(), ""]
    parts += ["## Environment", "", environment_block(runs), ""]
    with open(path, "w") as handle:
        handle.write("\n".join(parts))


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def label(img: np.ndarray, text: str) -> np.ndarray:
    scale = max(0.5, img.shape[1] / 1400.0)
    banner_height = int(34 * scale)
    banner = np.full((banner_height, img.shape[1], 3), 35, np.uint8)
    cv2.putText(banner, text, (8, int(banner_height * 0.7)), cv2.FONT_HERSHEY_SIMPLEX,
                0.65 * scale, (255, 255, 255), max(1, int(round(scale))), cv2.LINE_AA)
    return np.vstack([banner, img])


def resize_to_height(img: np.ndarray, height: int) -> np.ndarray:
    scale = height / img.shape[0]
    return cv2.resize(img, (max(1, int(round(img.shape[1] * scale))), height), interpolation=cv2.INTER_AREA)


def resize_to_width(img: np.ndarray, width: int) -> np.ndarray:
    if img.shape[1] == width:
        return img
    scale = width / img.shape[1]
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (width, max(1, int(round(img.shape[0] * scale)))), interpolation=interpolation)


def hstack_to_height(imgs: Sequence[np.ndarray], height: int, gap: int = 6) -> np.ndarray:
    resized = [resize_to_height(img, height) for img in imgs]
    spacer = np.full((height, gap, 3), 20, np.uint8)
    parts = []
    for img in resized:
        parts += [img, spacer]
    return np.hstack(parts[:-1])


def vstack_to_width(imgs: Sequence[np.ndarray], width: int, gap: int = 6) -> np.ndarray:
    resized = [resize_to_width(img, width) for img in imgs]
    spacer = np.full((gap, width, 3), 20, np.uint8)
    parts = []
    for img in resized:
        parts += [img, spacer]
    return np.vstack(parts[:-1])


def placeholder(height: int, text: str) -> np.ndarray:
    panel = np.full((height, int(height * 4 / 3), 3), 70, np.uint8)
    cv2.putText(panel, text[:48], (12, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


# A size x size window around the centre (kept inside the image), enlarged by `scale`.
def crop_around(img: np.ndarray, centre: Tuple[int, int], size: int, scale: float) -> np.ndarray:
    height, width = img.shape[:2]
    size = min(size, height, width)
    x0 = int(np.clip(centre[0] - size // 2, 0, width - size))
    y0 = int(np.clip(centre[1] - size // 2, 0, height - size))
    crop = img[y0:y0 + size, x0:x0 + size]
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)


def heatmap(values: np.ndarray, vmax: float) -> np.ndarray:
    scaled = np.clip(values / max(vmax, 1e-6) * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)


def to_gray_float(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------

def grouped_bar(ax, groups: Sequence[str], series: Dict[str, Sequence[float]], ylabel: str, title: str = "",
                errors: Optional[Dict[str, Tuple[Sequence[float], Sequence[float]]]] = None, log: bool = False) -> None:
    width = 0.8 / max(1, len(series))
    positions = np.arange(len(groups))
    for i, (name, values) in enumerate(series.items()):
        values = [0.0 if v is None or not np.isfinite(v) else v for v in values]
        yerr = None
        if errors and name in errors:
            low, high = errors[name]
            yerr = [np.maximum(np.array(values) - np.array(low), 0), np.maximum(np.array(high) - np.array(values), 0)]
        ax.bar(positions + (i - (len(series) - 1) / 2) * width, values, width, label=name,
               color=COLOURS.get(name), yerr=yerr, capsize=3)
    ax.set_xticks(positions)
    ax.set_xticklabels(groups, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    if log:
        ax.set_yscale("log")
    ax.legend(fontsize=8)


def stacked_bar(ax, categories: Sequence[str], stacks: Dict[str, Sequence[float]], ylabel: str,
                errors: Optional[Tuple[Sequence[float], Sequence[float]]] = None, title: str = "") -> None:
    shades = ["#4c72b0", "#dd8452", "#55a868"]
    bottom = np.zeros(len(categories))
    for shade, (name, values) in zip(shades, stacks.items()):
        ax.bar(categories, values, bottom=bottom, label=name, color=shade)
        bottom += np.array(values)
    if errors:
        low, high = errors
        ax.errorbar(categories, bottom, yerr=[np.maximum(bottom - low, 0), np.maximum(np.array(high) - bottom, 0)],
                    fmt="none", ecolor="black", capsize=4)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)


def scatter_labelled(ax, points: Sequence[Tuple[float, float, str, str, str]], xlabel: str, ylabel: str,
                     title: str = "") -> None:
    for x, y, text, colour, marker in points:
        ax.scatter([x], [y], color=colour, marker=marker, s=60)
        ax.annotate(text, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)


def line_sweep(ax, series: Dict[str, Tuple[Sequence[float], Sequence[float]]], xlabel: str, ylabel: str,
               title: str = "", point_labels: Optional[Dict[str, Sequence[str]]] = None,
               highlight_x: Optional[float] = None) -> None:
    for name, (xs, ys) in series.items():
        ax.plot(xs, ys, marker="o", label=name, color=COLOURS.get(name))
        if point_labels and name in point_labels:
            for x, y, text in zip(xs, ys, point_labels[name]):
                ax.annotate(text, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
    if highlight_x is not None:
        ax.axvline(highlight_x, color="grey", linestyle=":", label=f"current ({highlight_x:g})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)


# ---------------------------------------------------------------------------
# Metrics that measure outputs
# ---------------------------------------------------------------------------

def valid_pixels(img: np.ndarray) -> np.ndarray:
    return np.any(img > 0, axis=2)


def coverage_percent(img: np.ndarray) -> float:
    return float(valid_pixels(img).mean() * 100.0)


def laplacian_variance(gray: np.ndarray, region: Optional[np.ndarray] = None) -> float:
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    values = laplacian[region] if region is not None else laplacian
    return float(np.var(values)) if values.size else float("nan")


def sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    return cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))


def disc_kernel(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    mu_a, mu_b = blur(a), blur(b)
    var_a, var_b = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2
    covariance = blur(a * b) - mu_a * mu_b
    return ((2 * mu_a * mu_b + c1) * (2 * covariance + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))


# ---------------------------------------------------------------------------
# Benchmark 1: feature detection
# ---------------------------------------------------------------------------

@dataclass
class ImagePair:
    pair_id: str
    dataset: str
    description: str
    img_a: np.ndarray
    img_b: np.ndarray


@dataclass
class FeatureRow:
    group: str  # headline (default settings) or sweep (budget sweep, capped keypoints)
    pair: str
    detector: str
    max_features: int
    capped: bool
    keypoints_a: int
    keypoints_b: int
    raw_matches: int
    ratio_survivors: int
    survival_rate_pct: float
    inliers: int
    inlier_pct: float
    rmse_px: float
    coverage_pct: float
    fb_drift_px: float
    agreement_px: float
    descriptor_bytes: int
    detect_ms: float
    match_ms: float
    ransac_ms: float
    total_ms: float
    total_min_ms: float
    total_max_ms: float
    reliable: bool


@dataclass
class EndToEndRow:
    dataset: str
    detector: str
    success: bool
    runtime_ms: float
    runtime_min_ms: float
    runtime_max_ms: float
    width: int
    height: int
    error: str


def build_image_pairs(datasets: Sequence[BenchmarkDataset]) -> List[ImagePair]:
    by_name = {d.name: d.images for d in datasets}
    pairs = []
    if "dataset1" in by_name:
        imgs = by_name["dataset1"]
        pairs.append(ImagePair("dataset1_img0-img1", "dataset1", "data_1 img0-img1", imgs[0], imgs[1]))
    if "dataset2" in by_name:
        imgs = by_name["dataset2"]
        pairs.append(ImagePair("dataset2_img0-img1", "dataset2", "data_2 img0-img1", imgs[0], imgs[1]))
        pairs.append(ImagePair("dataset2_img1-img2", "dataset2", "data_2 img1-img2", imgs[1], imgs[2]))
    return pairs


def inlier_matches(result: features.MatchResult) -> Tuple[list, list]:
    if result.inlier_mask is None:
        return [], list(result.good_matches)
    flags = result.inlier_mask.ravel().astype(bool)
    inliers = [m for m, keep in zip(result.good_matches, flags) if keep]
    rejected = [m for m, keep in zip(result.good_matches, flags) if not keep]
    return inliers, rejected


def inlier_grid(result: features.MatchResult, shape: Tuple[int, int]) -> np.ndarray:
    grid = np.zeros((COVERAGE_GRID, COVERAGE_GRID), bool)
    inliers, _ = inlier_matches(result)
    height, width = shape
    for match in inliers:
        x, y = result.keypoints1[match.queryIdx].pt
        grid[min(int(y / height * COVERAGE_GRID), COVERAGE_GRID - 1),
             min(int(x / width * COVERAGE_GRID), COVERAGE_GRID - 1)] = True
    return grid


def projected_corners(img: np.ndarray, homography: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if homography is None:
        return None
    return warping.project_image_corners(img.shape[:2], homography)


# Mean drift of A's corners after mapping A->B->A. A correct pair of estimates composes to roughly the identity.
def forward_backward_drift(img_a: np.ndarray, h_ab: Optional[np.ndarray], h_ba: Optional[np.ndarray]) -> float:
    if h_ab is None or h_ba is None:
        return float("nan")
    height, width = img_a.shape[:2]
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    round_trip = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), h_ba @ h_ab).reshape(-1, 2)
    return float(np.mean(np.linalg.norm(round_trip - corners, axis=1)))


def run_matching(pair: ImagePair, detector: str, budget: int, capped: bool, runs: int):
    collected: List[features.MatchResult] = []

    def run():
        result = features.estimate_homography(
            pair.img_a, pair.img_b, method=detector, max_features=budget, cap_keypoints=capped
        )
        collected.append(result)
        return result

    measure(run, runs)
    timed = collected[-max(1, runs):]
    stages = {name: float(np.median([r.stage_times_ms[name] for r in timed])) for name in ("detect", "match", "ransac")}
    timing = timing_from_samples([r.exec_time_ms for r in timed])
    return collected[-1], stages, timing


def descriptor_size_bytes(img: np.ndarray, detector: str) -> int:
    _, descriptors, _ = features.detect_and_compute(img, detector, DEFAULT_BUDGET)
    return int(descriptors.shape[1] * descriptors.dtype.itemsize) if descriptors is not None else 0


def make_feature_row(group: str, pair: ImagePair, detector: str, budget: int, capped: bool, result,
                     stages: dict, timing: Timing, fb_drift: float, agreement: float, descriptor_bytes: int) -> FeatureRow:
    survivors = len(result.good_matches)
    raw = len(result.raw_matches)
    coverage = float(inlier_grid(result, pair.img_a.shape[:2]).mean() * 100.0)
    return FeatureRow(
        group, pair.pair_id, detector, budget, capped,
        len(result.keypoints1), len(result.keypoints2), raw, survivors,
        survivors / raw * 100.0 if raw else 0.0,
        result.num_inliers, result.inlier_ratio, result.rmse, coverage, fb_drift, agreement, descriptor_bytes,
        stages["detect"], stages["match"], stages["ransac"], timing.median_ms, timing.min_ms, timing.max_ms,
        result.num_inliers >= MIN_INLIERS
    )


def run_feature_pair(pair: ImagePair, runs: int, rows: List[FeatureRow], results: dict) -> None:
    homographies = {}
    for detector in DETECTORS:
        result, stages, timing = run_matching(pair, detector, DEFAULT_BUDGET, False, runs)
        backward = features.estimate_homography(pair.img_b, pair.img_a, method=detector)
        results[(pair.pair_id, detector)] = result
        homographies[detector] = result.H
        rows.append(make_feature_row(
            "headline", pair, detector, DEFAULT_BUDGET, False, result, stages, timing,
            forward_backward_drift(pair.img_a, result.H, backward.H), float("nan"),
            descriptor_size_bytes(pair.img_a, detector)
        ))
        print(f"  {pair.pair_id} {detector}: {result.num_inliers} inliers, {timing.median_ms:.0f} ms")

    # Cross-detector agreement: distance of each detector's corner projection from the per-corner median
    corner_sets = {d: projected_corners(pair.img_a, h) for d, h in homographies.items()}
    available = [c for c in corner_sets.values() if c is not None]
    if len(available) >= 2:
        median_corners = np.median(np.stack(available), axis=0)
        for row in rows:
            if row.group == "headline" and row.pair == pair.pair_id and corner_sets[row.detector] is not None:
                row.agreement_px = float(np.mean(np.linalg.norm(corner_sets[row.detector] - median_corners, axis=1)))


def run_budget_sweep(pair: ImagePair, runs: int, rows: List[FeatureRow]) -> None:
    for detector in DETECTORS:
        for budget in FEATURE_BUDGETS:
            result, stages, timing = run_matching(pair, detector, budget, True, runs)
            rows.append(make_feature_row("sweep", pair, detector, budget, True, result, stages, timing,
                                         float("nan"), float("nan"), 0))
            print(f"  sweep {pair.pair_id} {detector}@{budget}: {result.num_inliers} inliers, {timing.median_ms:.0f} ms")


def run_end_to_end(datasets: Sequence[BenchmarkDataset], runs: int, out_dir: str) -> Tuple[List[EndToEndRow], List[str]]:
    rows, files = [], []
    for dataset in datasets:
        if dataset.is_video:
            continue
        panels = []
        for detector in DETECTORS:
            def run(detector=detector):
                try:
                    # Plain RANSAC, like the rest of this benchmark, not the pipeline's current default (USAC_DEFAULT)
                    return mosaic_with_ransac(dataset.images, cv2.RANSAC, 3.5, detector), ""
                except (RuntimeError, cv2.error, ValueError) as error:
                    return None, str(error).strip().splitlines()[0][:120]

            (mosaic, error), timing = measure(run, runs)
            height, width = mosaic.shape[:2] if mosaic is not None else (0, 0)
            rows.append(EndToEndRow(dataset.name, detector, mosaic is not None, timing.median_ms, timing.min_ms,
                                    timing.max_ms, width, height, error))
            text = f"{detector}: {timing.median_ms / 1000:.1f}s" if mosaic is not None else f"{detector}: FAILED"
            panels.append(label(resize_to_height(mosaic, 700), text) if mosaic is not None
                          else label(placeholder(700, error or "failed"), text))
            print(f"  end-to-end {dataset.name} {detector}: {'ok' if mosaic is not None else 'FAILED'}")
        files.append(save_image(os.path.join(out_dir, f"panorama_{dataset.name}.png"), hstack_to_height(panels, 740)))
    return rows, files


def draw_match_panel(pair: ImagePair, result: features.MatchResult, detector: str) -> np.ndarray:
    inliers, rejected = inlier_matches(result)
    flags = cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    canvas = cv2.drawMatches(pair.img_a, result.keypoints1, pair.img_b, result.keypoints2, rejected, None,
                             matchColor=RED, singlePointColor=None, flags=flags)
    canvas = cv2.drawMatches(pair.img_a, result.keypoints1, pair.img_b, result.keypoints2, inliers, canvas,
                             matchColor=GREEN, singlePointColor=None,
                             flags=flags | cv2.DrawMatchesFlags_DRAW_OVER_OUTIMG)
    text = (f"{detector}: {len(result.keypoints1)}/{len(result.keypoints2)} keypoints, "
            f"{len(result.good_matches)} ratio survivors, {result.num_inliers} inliers (green) / "
            f"{len(rejected)} rejected (red)")
    return label(canvas, text)


def draw_keypoint_panel(pair: ImagePair, result: features.MatchResult, detector: str) -> np.ndarray:
    canvas = cv2.drawKeypoints(pair.img_a, result.keypoints1, None, color=(255, 200, 0),
                               flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    grid = inlier_grid(result, pair.img_a.shape[:2])
    overlay = canvas.copy()
    height, width = canvas.shape[:2]
    for row in range(COVERAGE_GRID):
        for column in range(COVERAGE_GRID):
            if grid[row, column]:
                x0, x1 = column * width // COVERAGE_GRID, (column + 1) * width // COVERAGE_GRID
                y0, y1 = row * height // COVERAGE_GRID, (row + 1) * height // COVERAGE_GRID
                cv2.rectangle(overlay, (x0, y0), (x1, y1), GREEN, -1)
    canvas = cv2.addWeighted(overlay, 0.3, canvas, 0.7, 0)
    return label(canvas, f"{detector}: inlier coverage {grid.mean() * 100:.0f}% of {COVERAGE_GRID}x{COVERAGE_GRID} grid")


def feature_images(pairs: Sequence[ImagePair], results: dict, out_dir: str) -> List[str]:
    files = []
    for pair in pairs:
        matches = [draw_match_panel(pair, results[(pair.pair_id, d)], d) for d in DETECTORS]
        files.append(save_image(os.path.join(out_dir, f"matches_{pair.pair_id}.png"), vstack_to_width(matches, 1800)))
        keypoints = [draw_keypoint_panel(pair, results[(pair.pair_id, d)], d) for d in DETECTORS]
        files.append(save_image(os.path.join(out_dir, f"keypoints_{pair.pair_id}.png"), hstack_to_height(keypoints, 760)))
    return files


def headline_rows(rows: Sequence[FeatureRow], pair: Optional[str] = None) -> List[FeatureRow]:
    return [r for r in rows if r.group == "headline" and (pair is None or r.pair == pair)]


def feature_charts(pairs: Sequence[ImagePair], rows: Sequence[FeatureRow], out_dir: str) -> List[str]:
    files = []

    # Funnel: keypoints -> ratio survivors -> inliers
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.2 * len(pairs), 4), squeeze=False)
    for ax, pair in zip(axes[0], pairs):
        by_detector = {r.detector: r for r in headline_rows(rows, pair.pair_id)}
        series = {d: [(by_detector[d].keypoints_a + by_detector[d].keypoints_b) / 2,
                      by_detector[d].ratio_survivors, by_detector[d].inliers] for d in DETECTORS}
        grouped_bar(ax, ["keypoints (avg)", "ratio survivors", "inliers"], series, "count (log)", pair.description, log=True)
    files.append(save_figure(fig, os.path.join(out_dir, "funnel.png")))

    # Stage times, averaged over the pairs
    stacks = {"detect": [], "match": [], "RANSAC": []}
    low, high = [], []
    for detector in DETECTORS:
        selected = [r for r in headline_rows(rows) if r.detector == detector]
        stacks["detect"].append(float(np.mean([r.detect_ms for r in selected])))
        stacks["match"].append(float(np.mean([r.match_ms for r in selected])))
        stacks["RANSAC"].append(float(np.mean([r.ransac_ms for r in selected])))
        low.append(float(np.mean([r.total_min_ms for r in selected])))
        high.append(float(np.mean([r.total_max_ms for r in selected])))
    fig, ax = plt.subplots(figsize=(5.5, 4))
    stacked_bar(ax, list(DETECTORS), stacks, "ms per pair (mean of pairs)", (low, high),
                "Where the time goes (error bars: min-max)")
    files.append(save_figure(fig, os.path.join(out_dir, "stage_time.png")))

    # Speed vs reliability from the budget sweep
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.6 * len(pairs), 4), squeeze=False)
    for ax, pair in zip(axes[0], pairs):
        series, point_labels = {}, {}
        for detector in DETECTORS:
            selected = sorted([r for r in rows if r.group == "sweep" and r.pair == pair.pair_id
                               and r.detector == detector], key=lambda r: r.max_features)
            series[detector] = ([r.total_ms for r in selected], [r.inliers for r in selected])
            point_labels[detector] = [str(r.max_features) for r in selected]
        line_sweep(ax, series, "total time (ms, median)", "RANSAC inliers", pair.description, point_labels)
        ax.axhline(MIN_INLIERS, color="grey", linestyle="--", label=f"{MIN_INLIERS} inliers (reliable)")
        ax.set_yscale("log")
        ax.legend(fontsize=7)
    files.append(save_figure(fig, os.path.join(out_dir, "speed_vs_reliability.png")))

    # Accuracy proxies
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    groups = [p.description for p in pairs]
    for ax, attribute, title in ((axes[0], "fb_drift_px", "Forward/backward drift (px, lower is better)"),
                                 (axes[1], "agreement_px", "Distance from cross-detector median (px)")):
        series = {d: [next(getattr(r, attribute) for r in headline_rows(rows, p.pair_id) if r.detector == d)
                      for p in pairs] for d in DETECTORS}
        grouped_bar(ax, groups, series, "px", title)
        ax.tick_params(axis="x", labelrotation=15)
    files.append(save_figure(fig, os.path.join(out_dir, "consistency.png")))
    return files


def feature_summary(pairs, rows: Sequence[FeatureRow], e2e_rows: Sequence[EndToEndRow], files: Sequence[str],
                    out_dir: str, runs: int) -> str:
    path = os.path.join(out_dir, "summary.md")
    headers = ["Pair", "Detector", "Keypoints A/B", "Raw", "Ratio survivors (rate)", "Inliers (%)", "RMSE px",
               "Coverage %", "F/B drift px", "Agreement px", "Desc. bytes", "detect/match/RANSAC ms",
               "Total ms (min-max)"]
    table_rows = [[r.pair, r.detector, f"{r.keypoints_a}/{r.keypoints_b}", r.raw_matches,
                   f"{r.ratio_survivors} ({r.survival_rate_pct:.0f}%)", f"{r.inliers} ({r.inlier_pct:.0f}%)",
                   fmt(r.rmse_px), fmt(r.coverage_pct, 0), fmt(r.fb_drift_px), fmt(r.agreement_px), r.descriptor_bytes,
                   f"{r.detect_ms:.0f}/{r.match_ms:.0f}/{r.ransac_ms:.0f}",
                   f"{r.total_ms:.0f} ({r.total_min_ms:.0f}-{r.total_max_ms:.0f})"] for r in headline_rows(rows)]
    print_table("Feature detection (default budget 3000)", headers, table_rows)

    sweep = [r for r in rows if r.group == "sweep"]
    sweep_headers = ["Pair", "Detector", "Budget", "Keypoints A/B (actual)", "Inliers", "Coverage %", "Total ms"]
    sweep_rows = [[r.pair, r.detector, r.max_features, f"{r.keypoints_a}/{r.keypoints_b}", r.inliers,
                   fmt(r.coverage_pct, 0), f"{r.total_ms:.0f}"] for r in sweep]
    print_table("Budget sweep (keypoints capped to the strongest N)", sweep_headers, sweep_rows)

    e2e_headers = ["Dataset", "Detector", "Success", "Runtime ms (min-max)", "Output size", "Error"]
    e2e_table = [[r.dataset, r.detector, r.success, f"{r.runtime_ms:.0f} ({r.runtime_min_ms:.0f}-{r.runtime_max_ms:.0f})",
                  f"{r.width}x{r.height}", r.error] for r in e2e_rows]
    print_table("End-to-end mosaic_images per detector", e2e_headers, e2e_table)

    ruled_out = sorted({(r.detector) for r in headline_rows(rows) 
                        if (r.inliers < MIN_INLIERS or (np.isfinite(r.fb_drift_px) and r.fb_drift_px > 3.0)
                             or not np.isfinite(r.fb_drift_px))})
    verdict = (f"Detectors failing the screening rule on at least one pair (fewer than {MIN_INLIERS} inliers "
               f"or forward/backward drift above 3px): {', '.join(ruled_out) if ruled_out else 'none'}.")

    images = lambda pattern: "\n\n".join(markdown_image(out_dir, f, f) for f in files if os.path.basename(f).startswith(pattern))
    sections = [
        ("Which RANSAC this benchmark uses", "Every number and image here, including the end-to-end panoramas, uses plain "
         "RANSAC (`cv2.RANSAC`, 3.5 px). The pipeline itself now defaults to `USAC_DEFAULT` (see the matching benchmark), so "
         "this benchmark does not describe the pipeline's current behaviour. In particular SIFT looks poor on data_1 here "
         "because of how plain RANSAC fits its clustered inliers; with `USAC_DEFAULT` the data_1 panoramas for SIFT, ORB and "
         "AKAZE are almost identical. Read the detector comparison with that in mind."),
        ("How to read this", "\n".join([
            "- **Keypoints / ratio survivors / inliers** form a funnel; a detector can't match what it doesn't detect, "
            "and a low ratio-test survival rate means ambiguous descriptors.",
            f"- **Inliers** are the correspondences the homography rests on; compare with {MIN_INLIERS} "
            "(`MIN_INLIERS_FOR_RELIABLE_MATCH`).",
            "- **RMSE** is computed only over inliers already within the 3.5px RANSAC threshold, so it is bounded and "
            "self-referential: useful for ranking, not ground-truth accuracy.",
            f"- **Coverage** is the % of an {COVERAGE_GRID}x{COVERAGE_GRID} grid over image A with at least one inlier; "
            "clustered inliers extrapolate badly across the rest of the image.",
            "- **F/B drift** is the mean drift of A's corners under H(B->A)·H(A->B): a ground-truth-free accuracy proxy "
            "(roughly 0 for a correct pair of estimates).",
            "- **Agreement** is each detector's corner distance from the per-corner median across detectors: the odd one "
            "out has probably failed.",
            "- Pairs are real image pairs only (no synthetic warps).",
        ])),
        ("Headline results (max_features = 3000, default pipeline settings)", markdown_table(headers, table_rows)),
        ("Budget sweep", "\n\n".join([
            "Each detector is run at max_features in {500, 1000, 3000} with `cap_keypoints=True`, on the "
            "same pairs.\n\n" + markdown_table(sweep_headers, sweep_rows),
            "**Caveats.** AKAZE can only be capped, not raised: if it detects fewer than N keypoints at its default "
            "threshold, that budget point is just its natural count (see the actual keypoint counts above). The capping "
            "methods also differ: SIFT's `nfeatures` and the AKAZE cap keep the strongest responses, whereas ORB spreads "
            "its budget across pyramid scales. Keeping the strongest responses can cluster keypoints in high-contrast "
            "areas, which shows up in the coverage metric.",
        ])),
        ("End-to-end panoramas (plain RANSAC, not the pipeline default)", markdown_table(e2e_headers, e2e_table) + "\n\n" + images("panorama_")),
        ("Charts", "\n\n".join(markdown_image(out_dir, os.path.join(out_dir, n), n) for n in
                               ("funnel.png", "stage_time.png", "speed_vs_reliability.png", "consistency.png"))),
        ("Match and keypoint visualisations", images("matches_") + "\n\n" + images("keypoints_")),
        ("Choosing a detector", verdict + " Among the rest, prefer the best coverage and consistency, using time as "
                                          "the tie-breaker, then confirm against the end-to-end panoramas."),
    ]
    write_summary(path, "Feature detection benchmark: SIFT vs ORB vs AKAZE", sections, runs)
    return path


def run_feature_benchmark(datasets: Sequence[BenchmarkDataset], runs: int, out_dir: str, run_id: str) -> None:
    out_dir = ensure_dir(os.path.join(out_dir, "feature_detection", run_id))
    pairs = build_image_pairs(datasets)
    if not pairs:
        print("[features] No image datasets available")
        return

    print(">>> Feature detection benchmark")
    rows: List[FeatureRow] = []
    results: dict = {}
    for pair in pairs:
        run_feature_pair(pair, runs, rows, results)
    for pair in pairs:
        run_budget_sweep(pair, runs, rows)

    e2e_rows, e2e_files = run_end_to_end(datasets, runs, out_dir)
    files = feature_images(pairs, results, out_dir) + e2e_files
    feature_charts(pairs, rows, out_dir)
    write_csv(os.path.join(out_dir, "results.csv"), rows)
    write_csv(os.path.join(out_dir, "end_to_end.csv"), e2e_rows)
    summary = feature_summary(pairs, rows, e2e_rows, files, out_dir, runs)
    print(f"[features] Wrote {summary}")


# ---------------------------------------------------------------------------
# Benchmark 2: blending
# ---------------------------------------------------------------------------

@dataclass
class BlendRow:
    dataset: str
    group: str  # main (3 methods x gain off/on), levels_sweep (multiband, gain on) or mask_comparison (soft vs hard masks)
    method: str
    gain_compensation: bool
    levels: int  # 0 when not applicable
    seam_visibility: float
    exposure_step: float
    sharpness_retention: float
    runtime_ms: float
    runtime_min_ms: float
    runtime_max_ms: float


@dataclass
class BlendRegions:
    overlap_interior: np.ndarray  # Pixels covered by 2+ images, away from the image borders
    seam: np.ndarray  # Seam line (where the overwrite winner changes), dilated
    seam_pairs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]  # (ring pixels, side-a pixels, side-b pixels) per image pair


def max_pyramid_levels(canvas_shape: Tuple[int, int]) -> int:
    return max(1, int(math.floor(math.log2(min(canvas_shape) / MIN_PYRAMID_LEVEL_SIZE))))


def compute_blend_regions(masks: Sequence[np.ndarray]) -> BlendRegions:
    valid = np.stack([m > 0 for m in masks])
    overlap = valid.sum(axis=0) >= 2

    winner = np.full(valid.shape[1:], -1, np.int16)  # The image direct overwrite shows at each pixel
    for index, mask in enumerate(valid):
        winner[mask] = index

    pair_seams: Dict[Tuple[int, int], np.ndarray] = {}
    for axis in (0, 1):
        first = winner[:-1] if axis == 0 else winner[:, :-1]
        second = winner[1:] if axis == 0 else winner[:, 1:]
        differs = (first != second) & (first >= 0) & (second >= 0)
        for low, high in {tuple(sorted(p)) for p in zip(first[differs].tolist(), second[differs].tolist())}:
            hit = differs & (((first == low) & (second == high)) | ((first == high) & (second == low)))
            seam = pair_seams.setdefault((low, high), np.zeros(winner.shape, bool))
            if axis == 0:
                seam[:-1] |= hit
                seam[1:] |= hit
            else:
                seam[:, :-1] |= hit
                seam[:, 1:] |= hit

    all_seam = np.zeros(winner.shape, bool)
    seam_pairs = []
    for (low, high), seam in pair_seams.items():
        seam_u8 = seam.astype(np.uint8)
        near = cv2.dilate(seam_u8, disc_kernel(SEAM_RADIUS)) > 0
        wide = cv2.dilate(seam_u8, disc_kernel(STRIP_RADIUS)) > 0
        ring = wide & ~near
        seam_pairs.append((ring, ring & (winner == low), ring & (winner == high)))
        all_seam |= near

    interior = cv2.erode(overlap.astype(np.uint8), disc_kernel(SEAM_RADIUS + 2)) > 0
    return BlendRegions(interior, all_seam, seam_pairs)


@dataclass
class SourceStats:
    seam_gradient: float  # Mean Sobel magnitude of the source images along the seam
    laplacian_variance: float  # Max over sources of Laplacian variance inside the overlap


# Gradient of the source images at the seam is measured only where the 3x3 Sobel window is fully inside the image,
# otherwise the black border of the warped image would register as an edge.
def compute_source_stats(imgs: Sequence[np.ndarray], masks: Sequence[np.ndarray], regions: BlendRegions) -> SourceStats:
    gradient_sum = np.zeros(masks[0].shape, np.float32)
    count = np.zeros(masks[0].shape, np.float32)
    variances = []
    for img, mask in zip(imgs, masks):
        gray = to_gray_float(img)
        interior = (cv2.erode(mask, np.ones((5, 5), np.uint8)) > 0)
        gradient_sum += sobel_magnitude(gray) * interior
        count += interior
        variances.append(laplacian_variance(gray, regions.overlap_interior))
    usable = regions.seam & (count > 0)
    seam_gradient = float((gradient_sum[usable] / count[usable]).mean()) if usable.any() else float("nan")
    return SourceStats(seam_gradient, float(np.nanmax(variances)))


def blend_metrics(output: np.ndarray, regions: BlendRegions, stats: SourceStats) -> Tuple[float, float, float]:
    gray = to_gray_float(output)
    seam_visibility = float(sobel_magnitude(gray)[regions.seam].mean() / max(stats.seam_gradient, 1e-6))
    steps = [abs(float(gray[a].mean()) - float(gray[b].mean())) for _, a, b in regions.seam_pairs if a.any() and b.any()]
    sharpness = laplacian_variance(gray, regions.overlap_interior) / max(stats.laplacian_variance, 1e-6)
    return seam_visibility, float(np.mean(steps)) if steps else float("nan"), float(sharpness)


# Windows for the close-up crops, chosen on the direct-overwrite output: where the seam edge is strongest and
# where the overlap is most textured.
def choose_crop_centres(overwrite_output: np.ndarray, regions: BlendRegions) -> Dict[str, Tuple[int, int]]:
    gray = to_gray_float(overwrite_output)
    edge = cv2.boxFilter(sobel_magnitude(gray), -1, (31, 31))
    texture = cv2.boxFilter(cv2.Laplacian(gray, cv2.CV_32F) ** 2, -1, (31, 31))
    centres = {}
    for name, score, region in (("seam", edge, regions.seam), ("texture", texture, regions.overlap_interior)):
        masked = np.where(region, score, -1.0)
        y, x = np.unravel_index(int(np.argmax(masked)), masked.shape)
        centres[name] = (int(x), int(y))
    return centres


def run_blend_method(method: str, imgs: List[np.ndarray], masks: List[np.ndarray], levels: int = 4) -> np.ndarray:
    if method == "overwrite":
        return warping.blend_direct_overwrite(imgs, masks)
    if method == "feather":
        return warping.blend_distance_feather(imgs, masks)
    return warping.blend_multiband_pyramid(imgs, masks, num_levels=levels, hard_masks=method == "multiband_hard")


def weights_visual(masks: Sequence[np.ndarray], levels: int) -> np.ndarray:
    exponent_weights = [np.power(cv2.distanceTransform(m, cv2.DIST_L2, 5), warping.FEATHER_EXPONENT) for m in masks]
    total = np.maximum(np.sum(exponent_weights, axis=0), 1e-6)
    feather = (exponent_weights[0] / total).astype(np.float32)
    partition = warping.compute_partition_weights(list(masks))[0]
    panels = [("feather weight (distance^%.1f, image 0)" % warping.FEATHER_EXPONENT, feather)]
    for level, weights in enumerate(warping.build_gaussian_pyramid(partition, levels)):
        panels.append((f"multiband partition weight, level {level}", weights))
    height = 300
    images = []
    for text, weights in panels:
        gray = cv2.applyColorMap(np.uint8(np.clip(weights, 0, 1) * 255), cv2.COLORMAP_VIRIDIS)
        images.append(label(resize_to_height(gray, height), text))
    columns = 3
    rows = [hstack_to_height(images[i:i + columns], images[0].shape[0]) for i in range(0, len(images), columns)]
    return vstack_to_width(rows, max(r.shape[1] for r in rows))


def diff_visual(output: np.ndarray, reference: np.ndarray, method: str) -> np.ndarray:
    difference = np.max(cv2.absdiff(output, reference), axis=2).astype(np.float32)
    vmax = max(float(np.percentile(difference, 99.5)), 8.0)
    return label(resize_to_width(heatmap(difference, vmax), 1400), f"|{method} - overwrite| (colour scale 0..{vmax:.0f} grey levels)")


def run_blending_dataset(dataset: BenchmarkDataset, runs: int, out_dir: str) -> List[BlendRow]:
    print(f"  blending {dataset.name}")
    imgs = dataset.images
    chain, anchor = stitcher_pipeline.compute_homography_chain(imgs, anchor_mode="center", method=stitcher_pipeline.DEFAULT_DETECTOR)
    offset, canvas_size = warping.compute_canvas_bounds([i.shape[:2] for i in imgs], chain)
    warped, masks = stitcher_pipeline.warp_images(offset, canvas_size, chain, imgs)
    inputs = {False: warped, True: warping.apply_gain_compensation(warped, masks, anchor_idx=anchor)}

    regions = compute_blend_regions(masks)
    stats = {gain: compute_source_stats(inputs[gain], masks, regions) for gain in (False, True)}
    overwrite_gain = warping.blend_direct_overwrite(inputs[True], masks)
    crop_centres = choose_crop_centres(overwrite_gain, regions)
    max_levels = max_pyramid_levels((canvas_size[1], canvas_size[0]))

    rows: List[BlendRow] = []
    grid_panels: Dict[Tuple[str, bool], np.ndarray] = {}
    seam_crops: Dict[str, Dict[str, np.ndarray]] = {}
    level_crops: Dict[int, np.ndarray] = {}
    files: List[str] = []

    def evaluate(group, method, gain, levels):
        output, timing = measure(lambda: run_blend_method(method, inputs[gain], masks, levels), runs)
        seam_visibility, step, sharpness = blend_metrics(output, regions, stats[gain])
        rows.append(BlendRow(dataset.name, group, method, gain, levels if method.startswith("multiband") else 0, seam_visibility,
                             step, sharpness, timing.median_ms, timing.min_ms, timing.max_ms))
        return output

    for method in BLEND_METHODS:
        for gain in (False, True):
            output = evaluate("main", method, gain, 4)
            grid_panels[(method, gain)] = label(resize_to_width(output, 700),
                                                f"{method}, gain {'on' if gain else 'off'}")
            if gain:
                seam_crops[method] = {name: crop_around(output, centre, CROP_SIZE, 2.0)
                                      for name, centre in crop_centres.items()}
                if method != "overwrite":
                    files.append(save_image(os.path.join(out_dir, f"diff_{dataset.name}_{method}.png"),
                                            diff_visual(output, overwrite_gain, method)))

    for levels in range(1, max_levels + 1):
        output = evaluate("levels_sweep", "multiband", True, levels)
        level_crops[levels] = label(crop_around(output, crop_centres["seam"], CROP_SIZE, 2.0), f"{levels} levels")
    print(f"    multiband sweep 1..{max_levels} levels done")

    mask_crops: Dict[str, Dict[str, np.ndarray]] = {}
    for method in MASK_METHODS:
        for gain in (False, True):
            output = evaluate("mask_comparison", method, gain, 4)
            if gain:
                mask_crops[method] = {name: crop_around(output, centre, CROP_SIZE, 2.0)
                                      for name, centre in crop_centres.items()}
    mask_rows = [hstack_to_height([label(mask_crops[m][name], f"{m} ({caption})") for m in MASK_METHODS],
                                  mask_crops[MASK_METHODS[0]][name].shape[0] + 40)
                 for name, caption in (("seam", "strongest overwrite seam edge"), ("texture", "most textured overlap"))]
    save_image(os.path.join(out_dir, f"mask_crops_{dataset.name}.png"), vstack_to_width(mask_rows, mask_rows[0].shape[1]))

    grid_rows = [hstack_to_height([grid_panels[(m, False)], grid_panels[(m, True)]], grid_panels[(m, False)].shape[0])
                 for m in BLEND_METHODS]
    save_image(os.path.join(out_dir, f"grid_{dataset.name}.png"), vstack_to_width(grid_rows, grid_rows[0].shape[1]))

    crop_rows = []
    for name, caption in (("seam", "strongest overwrite seam edge"), ("texture", "most textured overlap")):
        crop_rows.append(hstack_to_height([label(seam_crops[m][name], f"{m} ({caption})") for m in BLEND_METHODS],
                                          seam_crops["overwrite"][name].shape[0] + 40))
    save_image(os.path.join(out_dir, f"seam_crops_{dataset.name}.png"), vstack_to_width(crop_rows, crop_rows[0].shape[1]))

    ordered = [level_crops[level] for level in sorted(level_crops)]
    per_row = 4
    level_rows = []
    for start in range(0, len(ordered), per_row):
        chunk = ordered[start:start + per_row]
        while len(chunk) < per_row:
            chunk.append(np.zeros_like(chunk[0]))
        level_rows.append(hstack_to_height(chunk, chunk[0].shape[0]))
    save_image(os.path.join(out_dir, f"levels_crops_{dataset.name}.png"), vstack_to_width(level_rows, level_rows[0].shape[1]))
    save_image(os.path.join(out_dir, f"weights_{dataset.name}.png"), weights_visual(masks, 4))
    return rows


def blend_charts(rows: Sequence[BlendRow], dataset_names: Sequence[str], out_dir: str) -> None:
    main = [r for r in rows if r.group == "main"]
    configs = ["off", "on"]

    fig, axes = plt.subplots(len(dataset_names), 3, figsize=(14, 3.8 * len(dataset_names)), squeeze=False)
    for row_axes, name in zip(axes, dataset_names):
        for ax, attribute, title in zip(row_axes, ("seam_visibility", "sharpness_retention", "runtime_ms"),
                                        ("Seam visibility (1 = invisible)", "Sharpness retention (1 = no blur)",
                                         "Blend runtime (ms, median)")):
            series = {f"gain {c}": [next(getattr(r, attribute) for r in main if r.dataset == name and r.method == m
                                         and r.gain_compensation == (c == "on")) for m in BLEND_METHODS]
                      for c in configs}
            ax.set_prop_cycle(color=["#999999", "#0072B2"])
            width = 0.38
            for i, (series_name, values) in enumerate(series.items()):
                ax.bar(np.arange(3) + (i - 0.5) * width, values, width, label=series_name,
                       color=["#999999", "#0072B2"][i])
            ax.set_xticks(range(3))
            ax.set_xticklabels(BLEND_METHODS)
            ax.set_title(f"{name}: {title}", fontsize=9)
            ax.legend(fontsize=8)
    save_figure(fig, os.path.join(out_dir, "metrics.png"))

    fig, axes = plt.subplots(1, len(dataset_names), figsize=(5.5 * len(dataset_names), 4.2), squeeze=False)
    for ax, name in zip(axes[0], dataset_names):
        points = [(r.seam_visibility, r.sharpness_retention, f"{r.method}{'+gain' if r.gain_compensation else ''}",
                   COLOURS[r.method], "o" if r.gain_compensation else "s") for r in main if r.dataset == name]
        scatter_labelled(ax, points, "seam visibility (lower is better)", "sharpness retention (higher is better)", name)
    save_figure(fig, os.path.join(out_dir, "seam_vs_sharpness.png"))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, attribute, title in zip(axes, ("seam_visibility", "sharpness_retention", "runtime_ms"),
                                    ("Seam visibility", "Sharpness retention", "Runtime (ms, median)")):
        series = {}
        for name in dataset_names:
            sweep = sorted([r for r in rows if r.group == "levels_sweep" and r.dataset == name], key=lambda r: r.levels)
            series[name] = ([r.levels for r in sweep], [getattr(r, attribute) for r in sweep])
        line_sweep(ax, series, "multiband levels", title, title, highlight_x=stitcher_pipeline.MULTIBAND_PYRAMID_LEVELS)
    save_figure(fig, os.path.join(out_dir, "levels_sweep.png"))


def blend_summary(rows: Sequence[BlendRow], dataset_names: Sequence[str], out_dir: str, runs: int) -> str:
    headers = ["Dataset", "Method", "Gain", "Levels", "Seam visibility", "Exposure step", "Sharpness retention",
               "Runtime ms (min-max)"]
    table = lambda subset: [[r.dataset, r.method, "on" if r.gain_compensation else "off", r.levels or "-",
                             fmt(r.seam_visibility), fmt(r.exposure_step), fmt(r.sharpness_retention),
                             f"{r.runtime_ms:.0f} ({r.runtime_min_ms:.0f}-{r.runtime_max_ms:.0f})"] for r in subset]
    main_rows = table([r for r in rows if r.group == "main"])
    sweep_rows = table([r for r in rows if r.group == "levels_sweep"])
    mask_rows = table([r for r in rows if r.group == "mask_comparison"])
    print_table("Blending: methods x gain compensation", headers, main_rows)
    print_table("Blending: multiband levels sweep (gain on)", headers, sweep_rows)
    print_table("Blending: multiband soft vs hard masks", headers, mask_rows)

    def images(pattern):
        return "\n\n".join(markdown_image(out_dir, os.path.join(out_dir, pattern.format(n)), pattern.format(n))
                           for n in dataset_names)

    sections = [
        ("Method", "Per dataset the homography chain is computed once with the pipeline's default detector (`stitcher_pipeline.DEFAULT_DETECTOR`) and the images warped once; every "
                   "blender receives identical warped inputs and masks, so only the blending varies. Gain compensation "
                   "is crossed with the three methods (2a), and multiband is swept from 1 level to the most levels for "
                   "which the smallest pyramid level is still at least 8px on its shorter side (2b). Runtime covers the "
                   "blend call only (not warping or gain compensation)."),
        ("Metrics", "\n".join([
            "- **Seam visibility**: mean Sobel magnitude of the output on the seam line (where direct overwrite switches "
            "image, dilated by 3px) divided by that of the source images at the same pixels. About 1 means invisible; "
            "above 1 means the blend introduced an edge. Source gradients are only counted where their Sobel window "
            "lies inside the image, so the image border is not mistaken for an edge.",
            "- **Exposure step**: absolute mean luminance difference between thin strips (3-10px) either side of the seam.",
            "- **Sharpness retention**: Laplacian variance of the output in the overlap divided by the largest source "
            "Laplacian variance there. Below 1 means blur or ghosting from averaging slightly misaligned content.",
            "- **Runtime**: median blend time.",
        ])),
        ("2a. Methods x gain compensation", markdown_table(headers, main_rows) + "\n\n"
         + images("grid_{}.png") + "\n\n" + markdown_image(out_dir, os.path.join(out_dir, "metrics.png"), "metrics")
         + "\n\n" + markdown_image(out_dir, os.path.join(out_dir, "seam_vs_sharpness.png"), "seam vs sharpness")),
        ("Close-ups (gain on)", images("seam_crops_{}.png")),
        ("Where each method changes pixels", "\n\n".join(
            markdown_image(out_dir, os.path.join(out_dir, f"diff_{n}_{m}.png"), f"diff {n} {m}")
            for n in dataset_names for m in ("feather", "multiband"))),
        ("Blend weights", images("weights_{}.png")),
        ("2b. Multiband levels sweep (gain on)", markdown_table(headers, sweep_rows) + "\n\n"
         + markdown_image(out_dir, os.path.join(out_dir, "levels_sweep.png"), "levels sweep") + "\n\n"
         + images("levels_crops_{}.png")
         + "\n\nEach level halves the resolution, so the widest blending zone roughly doubles per level. With too few "
           "levels, brightness and colour change abruptly at the seam; with too many, colour spreads far into the "
           "neighbouring image and the extra cost brings no visible gain. The current pipeline value is "
           f"{stitcher_pipeline.MULTIBAND_PYRAMID_LEVELS}."),
        ("2c. Multiband soft vs hard masks", markdown_table(headers, mask_rows) + "\n\n"
         + images("mask_crops_{}.png")
         + "\n\n`multiband_soft` weights each image by its distance from the image edge, normalised to sum to 1, so "
           "every band is averaged across the whole overlap (this is what the pipeline uses). `multiband_hard` gives each "
           "pixel entirely to the image whose edge is furthest away, and only the per-level blur of the weights mixes the "
           "images, so fine detail comes from a single image. Hard masks usually score higher on sharpness retention, "
           "but where the images are misaligned they expose the misalignment as breaks instead of ghosting it, so judge "
           "them on the close-ups as well as the numbers."),
        ("Choosing a blending method", "Discard configurations whose seams are visible (seam visibility clearly above 1, "
                                       "or visible in the close-ups). Among the rest pick the highest sharpness retention; "
                                       "use runtime only as a tie-breaker unless it is prohibitive for the video mosaic."),
    ]
    path = os.path.join(out_dir, "summary.md")
    write_summary(path, "Blending benchmark: overwrite vs feather vs multiband", sections, runs)
    return path


def run_blending_benchmark(datasets: Sequence[BenchmarkDataset], runs: int, out_dir: str, run_id: str) -> None:
    out_dir = ensure_dir(os.path.join(out_dir, "blending", run_id))
    image_datasets = [d for d in datasets if not d.is_video]
    if not image_datasets:
        print("[blending] No image datasets available")
        return
    print(">>> Blending benchmark")
    rows: List[BlendRow] = []
    for dataset in image_datasets:
        rows += run_blending_dataset(dataset, runs, out_dir)
    names = [d.name for d in image_datasets]
    blend_charts(rows, names, out_dir)
    write_csv(os.path.join(out_dir, "results.csv"), rows)
    print(f"[blending] Wrote {blend_summary(rows, names, out_dir, runs)}")


# ---------------------------------------------------------------------------
# Benchmark 3: custom pipeline vs OpenCV Stitcher
# ---------------------------------------------------------------------------

@dataclass
class StitcherRow:
    dataset: str
    stitcher: str
    status: str
    runtime_ms: float
    runtime_min_ms: float
    runtime_max_ms: float
    width: int
    height: int
    coverage_pct: float
    sharpness: float
    registration_resol: float
    compositing_resol: float
    align_status: str
    align_inliers: int
    align_rmse_px: float
    region_pct: float
    mean_abs_diff: float
    ssim: float
    frames_used: int  # Input images that made it into the output (OpenCV can drop weakly linked ones)
    frames_total: int


# Each runner returns (status, panorama or None, number of input images used)
def run_custom(dataset: BenchmarkDataset):
    try:
        mosaic = stitcher_pipeline.mosaic_images(dataset.images, method=stitcher_pipeline.DEFAULT_DETECTOR, blend_mode="multiband",
                                                 use_gain_compensation=True, **dataset.pipeline_kwargs)
        return "OK", mosaic, len(dataset.images)
    except (RuntimeError, cv2.error, ValueError) as error:
        return f"FAILED: {str(error).strip().splitlines()[0][:100]}", None, 0


def run_opencv(dataset: BenchmarkDataset, name: str):
    stitcher = cv2.Stitcher_create(OPENCV_MODES[name])
    status, panorama = stitcher.stitch(dataset.images)
    status_name = OPENCV_STATUS_NAMES.get(status, f"STATUS_{status}")
    if status != cv2.Stitcher_OK:
        return status_name, None, 0
    return status_name, panorama, len(stitcher.component())


def opencv_resolutions(mode: int) -> Tuple[float, float]:
    stitcher = cv2.Stitcher_create(mode)
    return float(stitcher.registrationResol()), float(stitcher.compositingResol())


def comparable_sharpness(panorama: np.ndarray) -> float:
    resized = resize_to_width(panorama, SHARPNESS_COMPARE_WIDTH)
    valid = cv2.erode(valid_pixels(resized).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return laplacian_variance(to_gray_float(resized), valid)


@dataclass
class AlignmentResult:
    status: str
    inliers: int = 0
    rmse: float = float("nan")
    region_pct: float = float("nan")
    mean_abs_diff: float = float("nan")
    ssim: float = float("nan")


# Windows (centre points) of CROP_SIZE that fit entirely in the comparison region and don't overlap each other:
# the 3 with the highest mean difference, then the 2 most textured.
def choose_alignment_windows(diff: np.ndarray, texture: np.ndarray, region: np.ndarray) -> List[Tuple[str, int, int]]:
    half = CROP_SIZE // 2
    fits = cv2.boxFilter(region.astype(np.float32), -1, (CROP_SIZE, CROP_SIZE)) > 0.999
    fits[:half], fits[-half:], fits[:, :half], fits[:, -half:] = False, False, False, False
    windows = []
    for kind, source, count in (("difference", diff, 3), ("texture", texture, 2)):
        score = np.where(fits, cv2.boxFilter(source, -1, (CROP_SIZE, CROP_SIZE)), -np.inf)
        for _ in range(count):
            if not np.isfinite(score.max()):
                break
            y, x = np.unravel_index(int(np.argmax(score)), score.shape)
            windows.append((kind, int(x), int(y)))
            fits[max(0, y - CROP_SIZE + 1):y + CROP_SIZE, max(0, x - CROP_SIZE + 1):x + CROP_SIZE] = False
            score = np.where(fits, score, -np.inf)
    return windows


# Shrink an image so it is at most ALIGN_MAX_WIDTH wide. Returns the small image and the scale applied.
def shrink_for_alignment(image: np.ndarray) -> Tuple[np.ndarray, float]:
    scale = min(1.0, ALIGN_MAX_WIDTH / image.shape[1])
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), scale


# Pixels where the aligned OpenCV output and the custom output both have image content.
# OpenCV's own black borders (e.g. the curved spherical edge) are not image, so they are excluded.
def comparison_region(
    custom: np.ndarray, opencv_out: np.ndarray, aligned_mask: np.ndarray, homography: np.ndarray
) -> np.ndarray:
    canvas_size = (custom.shape[1], custom.shape[0])
    opencv_content = cv2.erode(valid_pixels(opencv_out).astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
    aligned_content = cv2.warpPerspective(opencv_content, homography, canvas_size, flags=cv2.INTER_NEAREST)
    region = (aligned_mask > 0) & (aligned_content > 0) & valid_pixels(custom)
    return cv2.erode(region.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0


# Both stitchers apply their own gain compensation, so match the per-channel mean/std of `image` to `reference`
# inside the region.
def match_channel_statistics(image: np.ndarray, reference: np.ndarray, region: np.ndarray) -> np.ndarray:
    normalised = image.astype(np.float32)
    for channel in range(3):
        mean_img, std_img = normalised[..., channel][region].mean(), normalised[..., channel][region].std()
        mean_ref, std_ref = reference[..., channel][region].mean(), reference[..., channel][region].std()
        normalised[..., channel] = (normalised[..., channel] - mean_img) * (std_ref / max(std_img, 1e-6)) + mean_ref
    return np.clip(normalised, 0, 255).astype(np.uint8)


# Save the difference overlay (with the chosen windows outlined) and a strip of close-up crops for each window.
def save_alignment_visuals(
    custom: np.ndarray, normalised: np.ndarray, difference: np.ndarray, region: np.ndarray,
    windows: Sequence[Tuple[str, int, int]], vmax: float, dataset: str, mode: str, out_dir: str
) -> None:
    faded = cv2.addWeighted(custom, 0.4, np.full_like(custom, 255), 0.6, 0)
    overlay = np.where(region[..., None], cv2.addWeighted(heatmap(difference, vmax), 0.8, faded, 0.2, 0), faded)
    view_scale = min(1.0, 2400 / custom.shape[1])
    view = cv2.resize(overlay, None, fx=view_scale, fy=view_scale, interpolation=cv2.INTER_AREA)

    crop_rows = []
    half = CROP_SIZE // 2
    for number, (kind, x, y) in enumerate(windows, start=1):
        left, top = int((x - half) * view_scale), int((y - half) * view_scale)
        right, bottom = int((x + half) * view_scale), int((y + half) * view_scale)
        cv2.rectangle(view, (left, top), (right, bottom), (255, 255, 255), 3)
        cv2.putText(view, str(number), (left + 6, top + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

        panels = [crop_around(custom, (x, y), CROP_SIZE, 2.0), crop_around(normalised, (x, y), CROP_SIZE, 2.0),
                  heatmap(crop_around(difference, (x, y), CROP_SIZE, 2.0), vmax)]
        panels = [p if p.ndim == 3 else cv2.cvtColor(p, cv2.COLOR_GRAY2BGR) for p in panels]
        names = ["custom", "aligned OpenCV", "difference"]
        crop_rows.append(label(hstack_to_height([label(p, n) for p, n in zip(panels, names)], panels[0].shape[0] + 40),
                               f"#{number} {kind} window at ({x}, {y})"))

    save_image(os.path.join(out_dir, f"{dataset}_aligned_diff_{mode}.png"),
               label(view, f"{dataset}: |custom - {mode}| after alignment (scale 0..{vmax:.0f}); crops outlined"))
    if crop_rows:
        save_image(os.path.join(out_dir, f"{dataset}_aligned_crops_{mode}.png"), vstack_to_width(crop_rows, crop_rows[0].shape[1]))


# Register an OpenCV output onto the custom output, then compare them in the area both cover.
def align_and_compare(custom: np.ndarray, opencv_out: np.ndarray, dataset: str, mode: str, out_dir: str) -> AlignmentResult:
    small_opencv, opencv_scale = shrink_for_alignment(opencv_out)
    small_custom, custom_scale = shrink_for_alignment(custom)
    result = features.estimate_homography(small_opencv, small_custom, method="SIFT")
    if result.H is None or result.num_inliers < MIN_INLIERS:
        return AlignmentResult("alignment failed", result.num_inliers, result.rmse)

    # Registration ran on the shrunken images, so convert the homography back to full-size pixel coordinates
    to_small_opencv = np.diag([opencv_scale, opencv_scale, 1.0])
    from_small_custom = np.diag([1 / custom_scale, 1 / custom_scale, 1.0])
    homography = from_small_custom @ result.H @ to_small_opencv
    aligned, aligned_mask = warping.warp_image_with_mask(opencv_out, homography, (custom.shape[1], custom.shape[0]))

    region = comparison_region(custom, opencv_out, aligned_mask, homography)
    if region.sum() < CROP_SIZE * CROP_SIZE:
        return AlignmentResult("alignment failed (no overlap)", result.num_inliers, result.rmse)

    normalised = match_channel_statistics(aligned, custom, region)
    gray_custom, gray_aligned = to_gray_float(custom), to_gray_float(normalised)
    difference = cv2.GaussianBlur(np.abs(gray_custom - gray_aligned), (0, 0), 2)
    texture = cv2.Laplacian(gray_custom, cv2.CV_32F) ** 2
    windows = choose_alignment_windows(difference, texture, region)
    vmax = max(float(np.percentile(difference[region], 99)), 8.0)
    save_alignment_visuals(custom, normalised, difference, region, windows, vmax, dataset, mode, out_dir)

    region_pct = float(region.sum() / max(valid_pixels(custom).sum(), 1) * 100.0)
    mean_abs_diff = float(np.abs(gray_custom - gray_aligned)[region].mean())
    ssim = float(ssim_map(gray_custom, gray_aligned)[region].mean())
    return AlignmentResult("ok", result.num_inliers, result.rmse, region_pct, mean_abs_diff, ssim)


# Each stitcher's outcome on one dataset: status, panorama (None on failure) and timing
StitcherOutput = Tuple[str, Optional[np.ndarray], Timing, int]


def run_all_stitchers(dataset: BenchmarkDataset, runs: int, out_dir: str) -> Dict[str, StitcherOutput]:
    runners = {"custom": lambda: run_custom(dataset)}
    runners.update({name: (lambda n=name: run_opencv(dataset, n)) for name in OPENCV_MODES})

    outputs = {}
    for name, runner in runners.items():
        (status, panorama, frames_used), timing = measure(runner, runs)
        outputs[name] = (status, panorama, timing, frames_used)
        print(f"    {name}: {status}, {timing.median_ms:.0f} ms, {frames_used}/{len(dataset.images)} images used")
        if panorama is not None:
            save_image(os.path.join(out_dir, f"{dataset.name}_{name}.png"), panorama)
    return outputs


def save_stitcher_comparison(dataset_name: str, outputs: Dict[str, StitcherOutput], out_dir: str) -> None:
    panels = []
    for name, (status, panorama, timing, frames_used) in outputs.items():
        caption = f"{name}: {timing.median_ms / 1000:.1f}s, {status}, {frames_used} images"
        image = resize_to_height(panorama, 600) if panorama is not None else placeholder(600, status)
        panels.append(label(image, caption))
    save_image(os.path.join(out_dir, f"{dataset_name}_comparison.png"), hstack_to_height(panels, panels[0].shape[0]))


# How well an OpenCV panorama lines up with the custom one. Not applicable to the custom output itself.
def compare_with_custom(
    name: str, panorama: Optional[np.ndarray], custom_output: Optional[np.ndarray], dataset_name: str, out_dir: str
) -> AlignmentResult:
    if name not in OPENCV_MODES:
        return AlignmentResult("n/a")
    if panorama is None or custom_output is None:
        return AlignmentResult("skipped (no output to compare)")

    alignment = align_and_compare(custom_output, panorama, dataset_name, name, out_dir)
    print(f"    alignment {name}: {alignment.status}, SSIM {fmt(alignment.ssim)}")
    return alignment


def make_stitcher_row(
    dataset_name: str, name: str, output: StitcherOutput, alignment: AlignmentResult, frames_total: int
) -> StitcherRow:
    status, panorama, timing, frames_used = output
    registration, compositing = opencv_resolutions(OPENCV_MODES[name]) if name in OPENCV_MODES else (float("nan"),) * 2
    height, width = panorama.shape[:2] if panorama is not None else (0, 0)
    coverage = coverage_percent(panorama) if panorama is not None else float("nan")
    sharpness = comparable_sharpness(panorama) if panorama is not None else float("nan")
    return StitcherRow(
        dataset_name, name, status, timing.median_ms, timing.min_ms, timing.max_ms, width, height,
        coverage, sharpness, registration, compositing, alignment.status, alignment.inliers, alignment.rmse,
        alignment.region_pct, alignment.mean_abs_diff, alignment.ssim, frames_used, frames_total
    )


def run_stitchers_dataset(dataset: BenchmarkDataset, runs: int, out_dir: str) -> List[StitcherRow]:
    print(f"  stitchers {dataset.name} ({len(dataset.images)} images)")
    outputs = run_all_stitchers(dataset, runs, out_dir)

    if dataset.is_video:
        save_keyframe_strip_visual(dataset.images, os.path.join(out_dir, f"{dataset.name}_keyframes.png"))
    save_stitcher_comparison(dataset.name, outputs, out_dir)

    custom_panorama = outputs["custom"][1]
    return [
        make_stitcher_row(dataset.name, name, output,
                          compare_with_custom(name, output[1], custom_panorama, dataset.name, out_dir),
                          len(dataset.images))
        for name, output in outputs.items()
    ]


def stitcher_charts(rows: Sequence[StitcherRow], dataset_names: Sequence[str], out_dir: str) -> None:
    stitchers = ["custom", *OPENCV_MODES]
    for filename, attribute, ylabel in (("runtime.png", "runtime_ms", "runtime (ms, median)"),
                                        ("coverage.png", "coverage_pct", "non-black pixels (%)")):
        series, errors = {}, {}
        for stitcher in stitchers:
            selected = [next(r for r in rows if r.dataset == d and r.stitcher == stitcher) for d in dataset_names]
            series[stitcher] = [getattr(r, attribute) for r in selected]
            if attribute == "runtime_ms":
                errors[stitcher] = ([r.runtime_min_ms for r in selected], [r.runtime_max_ms for r in selected])
        fig, ax = plt.subplots(figsize=(7, 4))
        grouped_bar(ax, list(dataset_names), series, ylabel, filename.split(".")[0], errors or None)
        save_figure(fig, os.path.join(out_dir, filename))


def stitcher_summary(rows: Sequence[StitcherRow], dataset_names: Sequence[str], out_dir: str, runs: int) -> str:
    headers = ["Dataset", "Stitcher", "Status", "Images used", "Runtime ms (min-max)", "Size", "Coverage %",
               "Sharpness (Lap. var)"]
    table = [[r.dataset, r.stitcher, r.status, f"{r.frames_used}/{r.frames_total}",
              f"{r.runtime_ms:.0f} ({r.runtime_min_ms:.0f}-{r.runtime_max_ms:.0f})",
              f"{r.width}x{r.height}", fmt(r.coverage_pct, 1), fmt(r.sharpness, 1)] for r in rows]
    align_headers = ["Dataset", "OpenCV mode", "Alignment", "Inliers", "RMSE px", "Region % of custom",
                     "Mean abs diff", "SSIM"]
    align_table = [[r.dataset, r.stitcher, r.align_status, r.align_inliers, fmt(r.align_rmse_px), fmt(r.region_pct, 1),
                    fmt(r.mean_abs_diff), fmt(r.ssim, 3)] for r in rows if r.stitcher in OPENCV_MODES]
    print_table("Stitchers", headers, table)
    print_table("Aligned comparison (custom vs OpenCV)", align_headers, align_table)

    registration, compositing = opencv_resolutions(cv2.Stitcher_PANORAMA)
    sections = [
        ("Setup", "\n".join([
            f"- **Custom**: `stitcher_pipeline.mosaic_images` with the settings `stitcher_pipeline.py` uses ({stitcher_pipeline.DEFAULT_DETECTOR} + "
            "multiband + gain compensation; the video also uses `anchor_mode=\"center\"` and affine regularisation).",
            "- **OpenCV**: `cv2.Stitcher_create(cv2.Stitcher_PANORAMA)` (spherical warp, bundle adjustment, graph-cut seams, "
            "multiband) and `cv2.Stitcher_create(cv2.Stitcher_SCANS)` (affine model, arguably fairer for the drone video). "
            f"`cv2.createStitcher` is the OpenCV 3 name; it was removed in OpenCV 4 and does not exist in the pinned "
            f"{cv2.__version__}.",
            "- **Images used**: OpenCV keeps only the largest group of images whose pairwise match confidence exceeds "
            "`panoConfidenceThresh` (default 1.0), so it can silently drop frames with weak overlap. Check this column "
            "before comparing runtime, coverage or SSIM across stitchers.",
            "- Every stitcher receives identical inputs: the same downscaled images, or the same video keyframes "
            "(selected with the pipeline's own settings).",
            f"- **Timing caveat**: OpenCV registers at about {registration} MP of resolution (`registrationResol`, default "
            f"{registration}) and composites at {'full' if compositing < 0 or compositing == 1.0 else compositing} "
            "resolution, so its runtime is not strictly like-for-like with the custom pipeline.",
        ])),
        ("Results", markdown_table(headers, table) + "\n\nSharpness is the Laplacian variance over valid pixels after "
                                                     "resizing every output to a common width; it is indicative only "
                                                     "because the projections differ. There is no reference image, so "
                                                     "visual quality is judged mainly by eye."),
        ("Charts", markdown_image(out_dir, os.path.join(out_dir, "runtime.png"), "runtime") + "\n\n"
         + markdown_image(out_dir, os.path.join(out_dir, "coverage.png"), "coverage")),
        ("Outputs", "\n\n".join(
            f"**{n}**\n\n" + markdown_image(out_dir, os.path.join(out_dir, f"{n}_comparison.png"), f"{n} comparison")
            + ("\n\n" + markdown_image(out_dir, os.path.join(out_dir, f"{n}_keyframes.png"), "keyframes")
               if n == "dataset3" else "") for n in dataset_names)),
        ("Expected differences", "\n".join([
            "- **Projection**: the custom pipeline is planar, so wide mosaics have stretched edges; OpenCV PANORAMA warps "
            "spherically.",
            "- **Seams**: OpenCV finds seams with graph cuts; the custom pipeline partitions by distance to image edges.",
            "- **Geometry**: OpenCV refines all cameras jointly with bundle adjustment; the custom pipeline chains "
            "pairwise homographies, which can drift on a long video sequence.",
        ])),
        ("Aligned comparison", "\n\n".join([
            "Each successful OpenCV output is registered onto the custom output (SIFT, on copies downscaled to at most "
            f"{ALIGN_MAX_WIDTH}px wide; needs at least {MIN_INLIERS} inliers or the comparison is skipped), warped into the "
            "custom frame, and exposure-normalised (per-channel mean/std matched inside the comparison region). The "
            "difference map is the Gaussian-blurred (sigma 2) absolute luminance difference; SSIM uses the standard "
            "11x11 Gaussian-window formula. Crop windows are 256x256 shown at 2x: the 3 non-overlapping windows with the "
            "highest mean difference and the 2 most textured.\n\n" + markdown_table(align_headers, align_table),
            "**Interpreting it:** one homography cannot map a spherical PANORAMA output exactly onto a planar custom "
            "output, so differences that grow towards the edges of the comparison region come from the projection, not "
            "stitching errors. Localised differences away from the edges are the meaningful ones: ghosting, misaligned "
            "seams, or detail lost to blending. SCANS should align more closely because it uses an affine model.",
            "\n\n".join(markdown_image(out_dir, os.path.join(out_dir, f), f) for f in sorted(os.listdir(out_dir))
                        if "_aligned_" in f and f.endswith(".png")),
        ])),
    ]
    path = os.path.join(out_dir, "summary.md")
    write_summary(path, "Pipeline vs OpenCV Stitcher benchmark", sections, runs)
    return path


def run_stitchers_benchmark(datasets: Sequence[BenchmarkDataset], runs: int, out_dir: str, run_id: str) -> None:
    print(">>> Stitcher benchmark")
    out_dir = ensure_dir(os.path.join(out_dir, "stitchers", run_id))
    rows: List[StitcherRow] = []
    for dataset in datasets:
        rows += run_stitchers_dataset(dataset, runs, out_dir)
    names = [d.name for d in datasets]
    stitcher_charts(rows, names, out_dir)
    write_csv(os.path.join(out_dir, "results.csv"), rows)
    print(f"[stitchers] Wrote {stitcher_summary(rows, names, out_dir, runs)}")


# ---------------------------------------------------------------------------
# Benchmark 4: matching stage (brute force vs FLANN, ratio sweep, RANSAC options)
# ---------------------------------------------------------------------------

# SIFT and ORB were dropped after the first full run: no matching option clearly improved either of them.
MATCHING_DETECTORS = (stitcher_pipeline.DEFAULT_DETECTOR,)
MATCH_RATIOS = (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
BASELINE_RATIO = 0.75
BASELINE_RANSAC = "RANSAC@3.5"
RESCORE_THRESHOLD_PX = 3.5  # Every homography is re-scored against its survivors at this common threshold
FLANN_CHECKS = (50, 150)
FLANN_BUDGETS = (500, 1000, 3000)
RANSAC_CONFIGS = [  # (name, cv2 method, reprojection threshold)
    (BASELINE_RANSAC, cv2.RANSAC, 3.5), ("RANSAC@2.0", cv2.RANSAC, 2.0), ("RANSAC@5.0", cv2.RANSAC, 5.0),
    ("LMEDS", cv2.LMEDS, 3.5), ("RHO@3.5", cv2.RHO, 3.5),
    ("USAC_DEFAULT@3.5", cv2.USAC_DEFAULT, 3.5), ("USAC_ACCURATE@3.5", cv2.USAC_ACCURATE, 3.5),
    ("USAC_MAGSAC@3.5", cv2.USAC_MAGSAC, 3.5), ("USAC_MAGSAC@2.0", cv2.USAC_MAGSAC, 2.0),
    ("USAC_MAGSAC@5.0", cv2.USAC_MAGSAC, 5.0),
]
BOOTSTRAP_BATCHES = 6
BOOTSTRAP_BATCH_SIZE = 8
BOOTSTRAP_FRACTION = 0.8
BOOTSTRAP_SEED = 0

# A difference only counts if it exceeds both the noise and this practical minimum: ("rel", fraction) or ("abs", px)
PRACTICAL_COUNT, PRACTICAL_TIME, PRACTICAL_PX = ("rel", 0.10), ("rel", 0.20), ("abs", 1.0)

NAN = float("nan")


@dataclass
class MatchingRow:
    benchmark: str  # flann, ratio or ransac
    pair: str
    detector: str
    config: str
    variant: str = ""  # Descriptor budget for the FLANN benchmark
    descriptors: int = 0  # Mean descriptors per image
    survivors: int = 0
    correct: int = 0  # Survivors that reproject within 3.5px of the reference homography
    precision_pct: float = NAN
    rescored_inliers: int = 0
    coverage_pct: float = NAN
    fb_drift_px: float = NAN
    stability_px: float = NAN  # Bootstrap spread of A's projected corners
    stability_noise_px: float = NAN  # Interquartile range of the stability estimate across bootstrap batches
    fb_drift_noise_px: float = NAN  # The same for forward/backward drift (refitting both directions on resamples)
    bootstrap_failures: int = 0
    time_ms: float = NAN
    time_min_ms: float = NAN
    time_max_ms: float = NAN
    recovered_pct: float = NAN  # FLANN only: share of brute force's survivors that it also finds
    extra_pct: float = NAN  # FLANN only: share of its survivors that brute force doesn't have


@dataclass
class MatchingContext:
    pair: ImagePair
    detector: str
    kp_a: tuple
    kp_b: tuple
    desc_a: np.ndarray
    desc_b: np.ndarray
    norm: int
    knn_ab: list  # Brute-force 2-nearest-neighbour candidates A->B and B->A, computed once
    knn_ba: list
    ref_h: np.ndarray  # Reference homography from the pipeline's default settings
    affine: bool = False  # Fit affine transforms instead of homographies (the video pipeline does)


def knn_candidates(desc_query, desc_train, norm: int) -> list:
    if not features.has_enough_descriptors(desc_query, desc_train):
        return []
    return list(features.create_matcher(norm).knnMatch(desc_query, desc_train, k=2))


def survivors_at(candidates: list, ratio: float) -> list:
    return features.apply_ratio_test(candidates, ratio)[1]


def reprojection_errors(points_a: np.ndarray, points_b: np.ndarray, homography: np.ndarray) -> np.ndarray:
    predicted = cv2.perspectiveTransform(points_a.reshape(-1, 1, 2).astype(np.float32), homography).reshape(-1, 2)
    return np.linalg.norm(predicted - points_b, axis=1)


# With affine=True the fit is an affine transform (returned as a 3x3 matrix), as the video pipeline uses.
def fit_homography(points_a: np.ndarray, points_b: np.ndarray, method: int, threshold: float,
                   affine: bool = False) -> Optional[np.ndarray]:
    if len(points_a) < features.MIN_MATCHES_FOR_TRANSFORM:
        return None
    try:
        homography, _ = features.fit_transform_with_ransac(points_a, points_b, threshold, affine, method)
    except cv2.error:
        return None
    return homography


def build_matching_context(pair: ImagePair, detector: str, affine: bool = False) -> Optional[MatchingContext]:
    kp_a, desc_a, norm = features.detect_and_compute(pair.img_a, detector, DEFAULT_BUDGET)
    kp_b, desc_b, _ = features.detect_and_compute(pair.img_b, detector, DEFAULT_BUDGET)
    knn_ab, knn_ba = knn_candidates(desc_a, desc_b, norm), knn_candidates(desc_b, desc_a, norm)
    survivors = survivors_at(knn_ab, BASELINE_RATIO)
    points = features.get_matched_points(survivors, kp_a, kp_b) if survivors else None
    reference = fit_homography(*points, cv2.RANSAC, 3.5, affine) if points else None
    if reference is None:
        print(f"  [matching] No reference homography for {pair.pair_id} {detector}; skipping")
        return None
    return MatchingContext(pair, detector, kp_a, kp_b, desc_a, desc_b, norm, knn_ab, knn_ba, reference, affine)


def correct_count(survivors: list, kp_a, kp_b, reference: np.ndarray) -> int:
    if not survivors:
        return 0
    points_a, points_b = features.get_matched_points(survivors, kp_a, kp_b)
    return int((reprojection_errors(points_a, points_b, reference) <= RESCORE_THRESHOLD_PX).sum())


def grid_coverage_percent(points: np.ndarray, shape: Tuple[int, int]) -> float:
    grid = np.zeros((COVERAGE_GRID, COVERAGE_GRID), bool)
    height, width = shape
    for x, y in points:
        grid[min(int(y / height * COVERAGE_GRID), COVERAGE_GRID - 1), min(int(x / width * COVERAGE_GRID), COVERAGE_GRID - 1)] = True
    return float(grid.mean() * 100.0)


@dataclass
class Downstream:
    rescored_inliers: int = 0
    coverage_pct: float = NAN
    fb_drift_px: float = NAN


# What the survivors give downstream: the homography fitted with `method`, re-scored at a common threshold, and the
# forward/backward drift of that fit.
def downstream_metrics(img_a, kp_a, kp_b, survivors_ab: list, survivors_ba: list, method: int, threshold: float,
                       affine: bool = False) -> Downstream:
    if len(survivors_ab) < features.MIN_MATCHES_FOR_TRANSFORM:
        return Downstream()
    points_a, points_b = features.get_matched_points(survivors_ab, kp_a, kp_b)
    forward = fit_homography(points_a, points_b, method, threshold, affine)
    if forward is None:
        return Downstream()
    inliers = reprojection_errors(points_a, points_b, forward) <= RESCORE_THRESHOLD_PX
    backward = None
    if len(survivors_ba) >= features.MIN_MATCHES_FOR_TRANSFORM:
        back_b, back_a = features.get_matched_points(survivors_ba, kp_b, kp_a)
        backward = fit_homography(back_b, back_a, method, threshold, affine)
    return Downstream(int(inliers.sum()), grid_coverage_percent(points_a[inliers], img_a.shape[:2]),
                      forward_backward_drift(img_a, forward, backward))


@dataclass
class Bootstrap:
    stability_px: float = NAN
    stability_noise_px: float = NAN
    drift_noise_px: float = NAN
    failures: int = 0


# How much does the fitted homography move when 20% of the matches are left out? Measured as the spread of A's four
# projected corners over repeated resamples (both directions are refitted, which also gives a spread for the
# forward/backward drift). The resamples are split into batches, so the variation between batches gives a noise estimate.
# cv2.findHomography itself is deterministic, so simply repeating it would show nothing.
def bootstrap_estimates(img_a, kp_a, kp_b, survivors_ab: list, survivors_ba: list, method: int, threshold: float,
                        affine: bool = False) -> Bootstrap:
    minimum = 2 * features.MIN_MATCHES_FOR_TRANSFORM
    if len(survivors_ab) < minimum or len(survivors_ba) < minimum:
        return Bootstrap()
    forward_a, forward_b = features.get_matched_points(survivors_ab, kp_a, kp_b)
    back_b, back_a = features.get_matched_points(survivors_ba, kp_b, kp_a)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sizes = (int(len(survivors_ab) * BOOTSTRAP_FRACTION), int(len(survivors_ba) * BOOTSTRAP_FRACTION))
    stability_batches, drift_batches, failures = [], [], 0
    for _ in range(BOOTSTRAP_BATCHES):
        corners, drifts = [], []
        for _ in range(BOOTSTRAP_BATCH_SIZE):
            chosen_ab = rng.choice(len(survivors_ab), sizes[0], replace=False)
            chosen_ba = rng.choice(len(survivors_ba), sizes[1], replace=False)
            forward = fit_homography(forward_a[chosen_ab], forward_b[chosen_ab], method, threshold, affine)
            backward = fit_homography(back_b[chosen_ba], back_a[chosen_ba], method, threshold, affine)
            projected = warping.project_image_corners(img_a.shape[:2], forward) if forward is not None else None
            if projected is None or not np.isfinite(projected).all():
                failures += 1
                continue
            corners.append(projected)
            drift = forward_backward_drift(img_a, forward, backward)
            if np.isfinite(drift):
                drifts.append(drift)
        if len(corners) >= 3:
            stability_batches.append(float(np.mean(np.sqrt(np.stack(corners).var(axis=0).sum(axis=1)))))
        if len(drifts) >= 3:
            drift_batches.append(float(np.median(drifts)))

    def iqr(values):
        return float(np.subtract(*np.percentile(values, [75, 25]))) if len(values) >= 2 else NAN

    return Bootstrap(float(np.median(stability_batches)) if stability_batches else NAN, iqr(stability_batches),
                     iqr(drift_batches), failures)


def estimation_row(benchmark: str, ctx: MatchingContext, config: str, ratio: float, method: int, threshold: float,
                   runs: int) -> MatchingRow:
    survivors_ab, survivors_ba = survivors_at(ctx.knn_ab, ratio), survivors_at(ctx.knn_ba, ratio)
    downstream = downstream_metrics(ctx.pair.img_a, ctx.kp_a, ctx.kp_b, survivors_ab, survivors_ba, method, threshold, ctx.affine)
    boot = bootstrap_estimates(ctx.pair.img_a, ctx.kp_a, ctx.kp_b, survivors_ab, survivors_ba, method, threshold, ctx.affine)
    correct = correct_count(survivors_ab, ctx.kp_a, ctx.kp_b, ctx.ref_h)
    time_row = (NAN, NAN, NAN)
    if len(survivors_ab) >= features.MIN_MATCHES_FOR_TRANSFORM:
        points_a, points_b = features.get_matched_points(survivors_ab, ctx.kp_a, ctx.kp_b)
        _, timing = measure(lambda: fit_homography(points_a, points_b, method, threshold, ctx.affine), runs)
        time_row = (timing.median_ms, timing.min_ms, timing.max_ms)
    return MatchingRow(
        benchmark, ctx.pair.pair_id, ctx.detector, config, "", (len(ctx.kp_a) + len(ctx.kp_b)) // 2,
        len(survivors_ab), correct, correct / len(survivors_ab) * 100.0 if survivors_ab else NAN,
        downstream.rescored_inliers, downstream.coverage_pct, downstream.fb_drift_px, boot.stability_px,
        boot.stability_noise_px, boot.drift_noise_px, boot.failures, *time_row
    )


def run_ratio_benchmark(contexts: Sequence[MatchingContext], runs: int) -> List[MatchingRow]:
    rows = []
    for ctx in contexts:
        for ratio in MATCH_RATIOS:
            rows.append(estimation_row("ratio", ctx, f"{ratio:.2f}", ratio, cv2.RANSAC, 3.5, runs))
        print(f"  ratio sweep {ctx.pair.pair_id} {ctx.detector}")
    return rows


def run_ransac_benchmark(contexts: Sequence[MatchingContext], runs: int) -> List[MatchingRow]:
    rows = []
    for ctx in contexts:
        for name, method, threshold in RANSAC_CONFIGS:
            rows.append(estimation_row("ransac", ctx, name, BASELINE_RATIO, method, threshold, runs))
        print(f"  ransac options {ctx.pair.pair_id} {ctx.detector}")
    return rows


VIDEO_RANSAC_CONFIGS = [  # The affine fit accepts these methods (not RHO)
    (BASELINE_RANSAC, cv2.RANSAC, 3.5), ("LMEDS", cv2.LMEDS, 3.5), ("USAC_DEFAULT@3.5", cv2.USAC_DEFAULT, 3.5),
    ("USAC_ACCURATE@3.5", cv2.USAC_ACCURATE, 3.5), ("USAC_MAGSAC@3.5", cv2.USAC_MAGSAC, 3.5),
]


def video_pairs(dataset: BenchmarkDataset) -> List[ImagePair]:
    imgs = dataset.images
    return [ImagePair(f"{dataset.name}_kf{i:02d}-kf{i + 1:02d}", dataset.name, f"video keyframes {i}-{i + 1}", imgs[i], imgs[i + 1])
            for i in range(len(imgs) - 1)]


# The video pipeline fits affine transforms between consecutive keyframes, so this is the RANSAC comparison on that path.
def run_video_ransac_benchmark(contexts: Sequence[MatchingContext], runs: int) -> List[MatchingRow]:
    rows = []
    for ctx in contexts:
        for name, method, threshold in VIDEO_RANSAC_CONFIGS:
            rows.append(estimation_row("video_ransac", ctx, name, BASELINE_RATIO, method, threshold, runs))
        print(f"  video ransac {ctx.pair.pair_id}")
    return rows


def run_flann_benchmark(contexts: Sequence[MatchingContext], runs: int) -> List[MatchingRow]:
    matchers = [("BF", False, 0)] + [(f"FLANN-{checks}", True, checks) for checks in FLANN_CHECKS]
    rows = []
    for ctx in contexts:
        img_a, img_b = ctx.pair.img_a, ctx.pair.img_b
        variants = [(str(budget), features.detect_and_compute(img_a, ctx.detector, budget, True),
                     features.detect_and_compute(img_b, ctx.detector, budget, True)) for budget in FLANN_BUDGETS]
        if len(ctx.kp_a) > DEFAULT_BUDGET * 1.05:  # Detectors without a keypoint limit (AKAZE) have a larger natural count
            variants.append(("default", (ctx.kp_a, ctx.desc_a, ctx.norm), (ctx.kp_b, ctx.desc_b, ctx.norm)))
        for variant, (kp_a, desc_a, norm), (kp_b, desc_b, _) in variants:
            reference_set, per_matcher = None, []
            for name, use_flann, checks in matchers:
                result, timing = measure(
                    lambda: features.match_descriptors(desc_a, desc_b, norm, BASELINE_RATIO, use_flann, checks), runs)
                survivors = result[1]
                found = {(m.queryIdx, m.trainIdx) for m in survivors}
                if name == "BF":
                    reference_set = found
                backward = features.match_descriptors(desc_b, desc_a, norm, BASELINE_RATIO, use_flann, checks)[1]
                downstream = downstream_metrics(img_a, kp_a, kp_b, survivors, backward, cv2.RANSAC, 3.5)
                correct = correct_count(survivors, kp_a, kp_b, ctx.ref_h)
                per_matcher.append(MatchingRow(
                    "flann", ctx.pair.pair_id, ctx.detector, name, variant, (len(kp_a) + len(kp_b)) // 2, len(survivors),
                    correct, correct / len(survivors) * 100.0 if survivors else NAN, downstream.rescored_inliers,
                    downstream.coverage_pct, downstream.fb_drift_px, NAN, NAN, NAN, 0,
                    timing.median_ms, timing.min_ms, timing.max_ms,
                    len(found & reference_set) / max(len(reference_set), 1) * 100.0,
                    len(found - reference_set) / max(len(found), 1) * 100.0))
            rows += per_matcher
        print(f"  flann {ctx.pair.pair_id} {ctx.detector}")
    return rows


# ---- Verdicts -------------------------------------------------------------

# +1 if the option is clearly better than the baseline on this metric, -1 if clearly worse, 0 if within the noise or the
# practical minimum, None if it can't be judged.
def metric_status(baseline: float, option: float, lower_is_better: bool, practical: Tuple[str, float],
                  noise: float = 0.0) -> Optional[int]:
    if not (np.isfinite(baseline) and np.isfinite(option)):
        return None
    kind, size = practical
    threshold = max(size * abs(baseline) if kind == "rel" else size, noise if np.isfinite(noise) else 0.0)
    improvement = baseline - option if lower_is_better else option - baseline
    return 1 if improvement > threshold else -1 if improvement < -threshold else 0


# CLEAR needs at least two pairs improving (or worsening) and none going the other way; conflicting evidence is MIXED.
def combine_statuses(per_pair: Sequence[Sequence[Optional[int]]]) -> str:
    better = worse = conflicted = 0
    for statuses in per_pair:
        known = [s for s in statuses if s is not None]
        if 1 in known and -1 in known:
            conflicted += 1
        elif 1 in known:
            better += 1
        elif -1 in known:
            worse += 1
    if conflicted or (better and worse):
        return "MIXED"
    if better >= 2:
        return "CLEAR (better)"
    if worse >= 2:
        return "CLEAR (worse)"
    return "SMALL"


def index_rows(rows: Sequence[MatchingRow], benchmark: str, detector: str, config: str, variant: str = "") -> Dict[str, MatchingRow]:
    return {r.pair: r for r in rows if r.benchmark == benchmark and r.detector == detector and r.config == config
            and r.variant == variant}


# metrics: (attribute, lower_is_better, practical minimum, noise function of the baseline row)
def compare_configs(base: Dict[str, MatchingRow], option: Dict[str, MatchingRow], metrics) -> str:
    per_pair = []
    for pair, base_row in base.items():
        if pair in option:
            per_pair.append([metric_status(getattr(base_row, attribute), getattr(option[pair], attribute), lower,
                                           practical, noise(base_row) if noise else 0.0)
                             for attribute, lower, practical, noise in metrics])
    return combine_statuses(per_pair)


# How many pairs the option beats / loses to / ties with the baseline on, for benchmarks with many pairs.
def pair_tally(base: Dict[str, MatchingRow], option: Dict[str, MatchingRow], metrics) -> str:
    better = worse = same = 0
    for pair, base_row in base.items():
        if pair not in option:
            continue
        known = [x for x in (metric_status(getattr(base_row, a), getattr(option[pair], a), lower, practical,
                                           noise(base_row) if noise else 0.0) for a, lower, practical, noise in metrics)
                 if x is not None]
        better += 1 in known and -1 not in known
        worse += -1 in known and 1 not in known
        same += not known or (1 not in known and -1 not in known) or (1 in known and -1 in known)
    return f"{better} / {worse} / {same}"


STABILITY_METRICS = [
    ("stability_px", True, PRACTICAL_PX, lambda row: row.stability_noise_px),
    ("fb_drift_px", True, PRACTICAL_PX, lambda row: row.fb_drift_noise_px),
]
FLANN_METRICS = [
    ("time_ms", True, PRACTICAL_TIME, lambda row: row.time_max_ms - row.time_min_ms),
    ("correct", False, PRACTICAL_COUNT, None),
]


def median_of(rows: Sequence[MatchingRow], attribute: str) -> float:
    values = [getattr(r, attribute) for r in rows if np.isfinite(getattr(r, attribute))]
    return float(np.median(values)) if values else NAN


# Ratios that can't be told apart from the current one: the unbroken run of ratios around 0.75 whose verdict against it is
# SMALL. Also returns every ratio that is clearly better than 0.75, best first.
def ratio_plateau(rows: Sequence[MatchingRow], detector: str) -> Tuple[List[str], List[str]]:
    base = index_rows(rows, "ratio", detector, f"{BASELINE_RATIO:.2f}")
    verdicts = {f"{r:.2f}": "baseline" if r == BASELINE_RATIO else
                compare_configs(base, index_rows(rows, "ratio", detector, f"{r:.2f}"), STABILITY_METRICS)
                for r in MATCH_RATIOS}
    ordered = [f"{r:.2f}" for r in MATCH_RATIOS]
    centre = ordered.index(f"{BASELINE_RATIO:.2f}")
    low = high = centre
    while low > 0 and verdicts[ordered[low - 1]] == "SMALL":
        low -= 1
    while high < len(ordered) - 1 and verdicts[ordered[high + 1]] == "SMALL":
        high += 1
    better = sorted((c for c, v in verdicts.items() if v == "CLEAR (better)"),
                    key=lambda c: median_of(per_pair_median([x for x in rows if x.benchmark == "ratio"],
                                                            detector=detector, config=c), "stability_px"))
    return ordered[low:high + 1], better


def plateau_text(plateau: Sequence[str]) -> str:
    return f"{min(plateau)}-{max(plateau)}" if len(plateau) > 1 else "no neighbouring ratio"


def matching_decisions(rows: Sequence[MatchingRow]) -> List[List[str]]:
    decisions = []
    for detector in MATCHING_DETECTORS:
        base = index_rows(rows, "flann", detector, "BF", "default") or index_rows(rows, "flann", detector, "BF", "3000")
        variant = "default" if index_rows(rows, "flann", detector, "BF", "default") else "3000"
        outcomes = {f"FLANN-{c}": compare_configs(base, index_rows(rows, "flann", detector, f"FLANN-{c}", variant), FLANN_METRICS)
                    for c in FLANN_CHECKS}
        winners = [c for c, v in outcomes.items() if v == "CLEAR (better)"]
        decisions.append(["Brute force vs FLANN", detector, "; ".join(f"{c}: {v}" for c, v in outcomes.items()),
                          f"switch to {winners[0]}" if winners else "keep brute force"])

        plateau, better = ratio_plateau(rows, detector)
        decisions.append(["Ratio sweep", detector,
                          f"indistinguishable from 0.75: {plateau_text(plateau)}; clearly better: {', '.join(better) or 'none'}",
                          f"use {better[0]}" if better else "keep 0.75"])

        for benchmark, label_text, configs in (("ransac", "RANSAC options (images)", RANSAC_CONFIGS),
                                               ("video_ransac", "RANSAC options (video, affine)", VIDEO_RANSAC_CONFIGS)):
            base = index_rows(rows, benchmark, detector, BASELINE_RANSAC)
            if not base:
                continue
            outcomes = {name: compare_configs(base, index_rows(rows, benchmark, detector, name), STABILITY_METRICS)
                        for name, _, _ in configs[1:]}
            winners = sorted((n for n, v in outcomes.items() if v == "CLEAR (better)"),
                             key=lambda n: median_of([r for r in rows if r.benchmark == benchmark and r.detector == detector
                                                      and r.config == n], "stability_px"))
            counts = {v: sum(1 for x in outcomes.values() if x == v) for v in set(outcomes.values())}
            decisions.append([label_text, detector, ", ".join(f"{n} {v}" for v, n in sorted((v, c) for v, c in counts.items())),
                              f"switch to {winners[0]}" if winners else f"keep {BASELINE_RANSAC}"])
    return decisions


# ---- Visual demonstration of the RANSAC options ----------------------------

DEMO_CONFIGS = (BASELINE_RANSAC, "USAC_DEFAULT@3.5", "USAC_MAGSAC@3.5")  # Previous default, the winner (now the pipeline default), and a contrast
DEMO_BOOTSTRAPS = 30


def ransac_settings(config: str) -> Tuple[int, float]:
    return next((method, threshold) for name, method, threshold in RANSAC_CONFIGS if name == config)


def bootstrap_homographies(ctx: MatchingContext, method: int, threshold: float) -> List[np.ndarray]:
    survivors = survivors_at(ctx.knn_ab, BASELINE_RATIO)
    points_a, points_b = features.get_matched_points(survivors, ctx.kp_a, ctx.kp_b)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample_size = int(len(survivors) * BOOTSTRAP_FRACTION)
    fits = (fit_homography(points_a[chosen], points_b[chosen], method, threshold)
            for chosen in (rng.choice(len(survivors), sample_size, replace=False) for _ in range(DEMO_BOOTSTRAPS)))
    return [h for h in fits if h is not None]


def full_fit(ctx: MatchingContext, method: int, threshold: float) -> Optional[np.ndarray]:
    survivors = survivors_at(ctx.knn_ab, BASELINE_RATIO)
    return fit_homography(*features.get_matched_points(survivors, ctx.kp_a, ctx.kp_b), method, threshold)


# A's four corners as projected by the full fit (bold) and by 30 resamples that each leave out 20% of the matches
# (faint). Tight outlines mean the matches pin the homography down; scattered ones mean it is unstable.
def stability_figure(ctx: MatchingContext, rows: Sequence[MatchingRow], path: str) -> None:
    height, width = ctx.pair.img_b.shape[:2]
    quads = {}
    for config in DEMO_CONFIGS:
        method, threshold = ransac_settings(config)
        fits = bootstrap_homographies(ctx, method, threshold)
        full = full_fit(ctx, method, threshold)
        quads[config] = (full, [warping.project_image_corners(ctx.pair.img_a.shape[:2], h) for h in fits])
    all_points = np.vstack([q for _, qs in quads.values() for q in qs if np.isfinite(q).all()] or [np.zeros((1, 2))])
    limit_x, limit_y = 2.0 * width, 2.0 * height  # Wild outliers are clipped to a window around B so the scatter is readable
    x_low, x_high = np.clip(np.percentile(all_points[:, 0], [2, 98]), -limit_x, limit_x + width)
    y_low, y_high = np.clip(np.percentile(all_points[:, 1], [2, 98]), -limit_y, limit_y + height)
    x_low, x_high = min(x_low, 0) - 0.1 * width, max(x_high, width) + 0.1 * width
    y_low, y_high = min(y_low, 0) - 0.1 * height, max(y_high, height) + 0.1 * height

    fig, axes = plt.subplots(1, len(DEMO_CONFIGS), figsize=(5.2 * len(DEMO_CONFIGS), 4.6), squeeze=False)
    for ax, config in zip(axes[0], DEMO_CONFIGS):
        full, resampled = quads[config]
        ax.add_patch(plt.Rectangle((0, 0), width, height, fill=False, edgecolor="grey", linestyle="--", label="image B"))
        for quad in resampled:
            ax.add_patch(plt.Polygon(quad, fill=False, edgecolor="#D55E00", alpha=0.25, linewidth=1))
        if full is not None:
            ax.add_patch(plt.Polygon(warping.project_image_corners(ctx.pair.img_a.shape[:2], full), fill=False,
                                     edgecolor="#0072B2", linewidth=2.2, label="full fit"))
        ax.plot([], [], color="#D55E00", alpha=0.6, label="20% resamples")
        ax.set_xlim(x_low, x_high)
        ax.set_ylim(y_high, y_low)
        ax.set_aspect("equal")
        row = index_rows(rows, "ransac", ctx.detector, config).get(ctx.pair.pair_id)
        ax.set_title(f"{config}\nstability {fmt(row.stability_px, 1) if row else 'n/a'} px", fontsize=10)
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle(f"Where image A's corners land in image B's frame: {ctx.pair.description} ({ctx.detector})", fontsize=11)
    save_figure(fig, path)


# The pipeline with only the RANSAC method swapped: the same detector, anchor, warping, gain compensation and multiband
# blending as mosaic_images, but chaining homographies fitted with `method`. (stitcher_pipeline.py is left unchanged.)
def mosaic_with_ransac(imgs: List[np.ndarray], method: int, threshold: float,
                       detector: str = stitcher_pipeline.DEFAULT_DETECTOR) -> np.ndarray:
    anchor = stitcher_pipeline.choose_anchor_index(len(imgs), "center")
    chain: List[Optional[np.ndarray]] = [None] * len(imgs)
    chain[anchor] = np.eye(3, dtype=np.float64)
    for index, neighbour in [(i, i + 1) for i in range(anchor - 1, -1, -1)] + [(i, i - 1) for i in range(anchor + 1, len(imgs))]:
        result = features.estimate_homography(imgs[index], imgs[neighbour], method=detector,
                                              ransac_threshold=threshold, ransac_method=method)
        if result.H is None:
            raise RuntimeError(f"Homography estimation failed between frame {index} and {neighbour}")
        chain[index] = stitcher_pipeline.normalise_homography(chain[neighbour] @ stitcher_pipeline.normalise_homography(result.H))
    offset, canvas_size = warping.compute_canvas_bounds([img.shape[:2] for img in imgs], chain)
    warped, masks = stitcher_pipeline.warp_images(offset, canvas_size, chain, imgs)
    warped = warping.apply_gain_compensation(warped, masks, anchor_idx=anchor)
    return stitcher_pipeline.apply_blend(warped, masks, "multiband")


# One worked example is enough: the numbers carry the comparison, and the finished panoramas barely differ.
DEMO_PAIR = "dataset1_img0-img1"  # The pair where the methods differ most in stability
DEMO_PANORAMA_DATASET = "dataset2"


def ransac_example_images(contexts: Sequence[MatchingContext], rows: Sequence[MatchingRow],
                          datasets: Sequence[BenchmarkDataset], out_dir: str) -> List[str]:
    files = []
    for ctx in contexts:
        if ctx.pair.pair_id == DEMO_PAIR:
            files.append(os.path.join(out_dir, f"ransac_stability_{DEMO_PAIR}.png"))
            stability_figure(ctx, rows, files[-1])
    for dataset in datasets:
        if dataset.name != DEMO_PANORAMA_DATASET:
            continue
        panels = []
        for config in DEMO_CONFIGS:
            method, threshold = ransac_settings(config)
            try:
                mosaic = mosaic_with_ransac(dataset.images, method, threshold)
                panels.append(label(resize_to_height(mosaic, 600), f"{config}: {mosaic.shape[1]}x{mosaic.shape[0]}"))
            except (RuntimeError, cv2.error) as error:
                panels.append(label(placeholder(600, str(error).strip().splitlines()[0]), f"{config}: FAILED"))
        files.append(save_image(os.path.join(out_dir, f"ransac_panorama_{dataset.name}.png"),
                                hstack_to_height(panels, panels[0].shape[0])))
    return files


# ---- Charts and summary ---------------------------------------------------

def per_pair_median(rows: Sequence[MatchingRow], **selectors) -> List[MatchingRow]:
    return [r for r in rows if all(getattr(r, key) == value for key, value in selectors.items())]


def flann_tradeoff_chart(flann: Sequence[MatchingRow], out_dir: str) -> None:
    configs = (("BF", "#444444"), ("FLANN-50", "#0072B2"), ("FLANN-150", "#D55E00"))
    fig, axes = plt.subplots(len(MATCHING_DETECTORS), 2, figsize=(11, 4.2 * len(MATCHING_DETECTORS)), squeeze=False)
    for (ax_time, ax_correct), detector in zip(axes, MATCHING_DETECTORS):
        pairs = sorted({r.pair for r in flann if r.detector == detector})

        def natural(pair, config):  # The detector's own keypoint count: "default", or the largest budget if it never exceeds it
            for variant in ("default", str(FLANN_BUDGETS[-1])):
                found = per_pair_median(flann, detector=detector, pair=pair, config=config, variant=variant)
                if found:
                    return found[0]

        labels = [f"{p.replace('dataset', 'data_').replace('_img', chr(10) + 'img')}\n{natural(p, 'BF').descriptors / 1000:.1f}k desc."
                  for p in pairs]
        width = 0.26
        for i, (config, colour) in enumerate(configs):
            chosen = [natural(p, config) for p in pairs]
            xs = [x + (i - 1) * width for x in range(len(pairs))]
            times = [r.time_ms for r in chosen]
            ax_time.bar(xs, times, width, color=colour, label=config,
                        yerr=[[r.time_ms - r.time_min_ms for r in chosen], [r.time_max_ms - r.time_ms for r in chosen]],
                        error_kw={"elinewidth": 1, "capsize": 2})
            for x, r in zip(xs, chosen):
                ax_time.annotate(f"{r.time_ms:.1f}" if r.time_ms < 10 else f"{r.time_ms:.0f}", (x, r.time_max_ms),
                                 xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7)
            if config != "BF":
                relative = [r.correct / natural(p, "BF").correct * 100.0 for p, r in zip(pairs, chosen)]
                ax_correct.plot(xs, relative, "o", color=colour, label=config)
                for x, v in zip(xs, relative):
                    ax_correct.annotate(f"{v:.1f}%", (x, v), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7)
        ax_time.set_yscale("log")
        ax_time.set_ylim(top=ax_time.get_ylim()[1] * 1.6)
        ax_time.set_ylabel("match time (ms, log scale; whiskers = min-max)")
        ax_time.set_title(f"{detector}: matching time at the natural keypoint count", fontsize=10)
        ax_correct.axhline(100, color=configs[0][1], label="BF (100%)")
        ax_correct.set_ylabel("correct matches (% of brute force)")
        ax_correct.set_title(f"{detector}: correct matches relative to brute force", fontsize=10)
        ax_correct.set_ylim(top=ax_correct.get_ylim()[1] + 1)
        for ax in (ax_time, ax_correct):
            ax.set_xticks(range(len(pairs)), labels, fontsize=8)
            ax.legend(fontsize=8)
    save_figure(fig, os.path.join(out_dir, "flann_tradeoff.png"))


def matching_charts(rows: Sequence[MatchingRow], out_dir: str) -> None:
    flann = [r for r in rows if r.benchmark == "flann"]
    fig, axes = plt.subplots(1, len(MATCHING_DETECTORS), figsize=(4.6 * len(MATCHING_DETECTORS), 4), squeeze=False)
    for ax, detector in zip(axes[0], MATCHING_DETECTORS):
        for config, colour in (("BF", "#444444"), ("FLANN-50", "#0072B2"), ("FLANN-150", "#D55E00")):
            points = []
            for variant in [*map(str, FLANN_BUDGETS), "default"]:
                selected = per_pair_median(flann, detector=detector, config=config, variant=variant)
                if selected:
                    points.append((median_of(selected, "descriptors"), median_of(selected, "time_ms")))
            if points:
                ax.plot(*zip(*sorted(points)), marker="o", label=config, color=colour)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("descriptors per image")
        ax.set_ylabel("match time (ms, median over pairs)")
        ax.set_title(detector, fontsize=10)
        ax.legend(fontsize=8)
    save_figure(fig, os.path.join(out_dir, "flann_vs_bf.png"))
    flann_tradeoff_chart(flann, out_dir)

    ratio = [r for r in rows if r.benchmark == "ratio"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, attribute, title in zip(axes, ("correct", "precision_pct", "stability_px"),
                                    ("Correct matches (median over pairs)", "Precision % (correct / survivors)",
                                     "Homography stability (px, lower is better)")):
        for detector in MATCHING_DETECTORS:
            ys = [median_of(per_pair_median(ratio, detector=detector, config=f"{r:.2f}"), attribute) for r in MATCH_RATIOS]
            ax.plot(MATCH_RATIOS, ys, marker="o", label=detector, color=COLOURS[detector])
        ax.axvline(BASELINE_RATIO, color="grey", linestyle=":", label="current (0.75)")
        ax.set_xlabel("Lowe ratio")
        ax.set_title(title, fontsize=10)
        if attribute == "correct":
            ax.set_yscale("log")
        if attribute == "stability_px":
            for detector in MATCHING_DETECTORS:
                plateau, _ = ratio_plateau(rows, detector)
                if len(plateau) > 1:
                    ax.axvspan(float(min(plateau)) - 0.01, float(max(plateau)) + 0.01, color=COLOURS[detector], alpha=0.1)
            ax.set_yscale("log")
        ax.legend(fontsize=8)
    save_figure(fig, os.path.join(out_dir, "ratio_sweep.png"))

    ransac_bar_chart(rows, "ransac", RANSAC_CONFIGS, os.path.join(out_dir, "ransac_options.png"))
    if any(r.benchmark == "video_ransac" for r in rows):
        ransac_bar_chart(rows, "video_ransac", VIDEO_RANSAC_CONFIGS, os.path.join(out_dir, "video_ransac_options.png"))


def ransac_bar_chart(rows: Sequence[MatchingRow], benchmark: str, configs, path: str) -> None:
    ransac = [r for r in rows if r.benchmark == benchmark]
    names = [name for name, _, _ in configs]
    fig, axes = plt.subplots(1, 2, figsize=(14 if len(names) > 6 else 10, 4.2))
    for ax, attribute, title in zip(axes, ("stability_px", "fb_drift_px"),
                                    ("Homography stability (px; bars = median, whiskers = pair range)",
                                     "Forward/backward drift (px; bars = median, whiskers = pair range)")):
        series, errors = {}, {}
        for detector in MATCHING_DETECTORS:
            per_config = [[getattr(r, attribute) for r in ransac if r.detector == detector and r.config == n
                           and np.isfinite(getattr(r, attribute))] or [NAN] for n in names]
            series[detector] = [float(np.median(v)) for v in per_config]
            errors[detector] = ([float(np.min(v)) for v in per_config], [float(np.max(v)) for v in per_config])
        grouped_bar(ax, names, series, "px", title, errors, log=True)
        ax.tick_params(axis="x", labelrotation=45)
    save_figure(fig, path)


def matching_summary(rows: Sequence[MatchingRow], out_dir: str, runs: int, demo_files: Sequence[str] = ()) -> str:
    decisions = matching_decisions(rows)
    decision_table = markdown_table(["Benchmark", "Detector", "Verdict", "Recommendation"], decisions)
    print_table("Matching: decisions", ["Benchmark", "Detector", "Verdict", "Recommendation"], decisions)

    def tables(benchmark, config_order, columns, variant="", tally=False):
        headers = ["Detector", "Config"] + [c[0] for c in columns] + ["Verdict vs baseline"] + (["Pairs better / worse / same"] if tally else [])
        table = []
        for detector in MATCHING_DETECTORS:
            base_config = config_order[0]
            base = index_rows(rows, benchmark, detector, base_config, variant)
            for config in config_order:
                selected = per_pair_median(rows, benchmark=benchmark, detector=detector, config=config, variant=variant)
                if not selected:
                    continue
                metrics = FLANN_METRICS if benchmark == "flann" else STABILITY_METRICS
                verdict = "baseline" if config == base_config else compare_configs(
                    base, index_rows(rows, benchmark, detector, config, variant), metrics)
                extra = (["-" if config == base_config else pair_tally(base, index_rows(rows, benchmark, detector, config, variant), metrics)]
                         if tally else [])
                table.append([detector, config] + [fmt(median_of(selected, attr), digits) for _, attr, digits in columns] + [verdict] + extra)
        return headers, table

    flann_columns = [("Match ms", "time_ms", 1), ("Survivors", "survivors", 0), ("Correct", "correct", 0),
                     ("Precision %", "precision_pct", 0), ("Recovered % of BF", "recovered_pct", 0),
                     ("Extra % not in BF", "extra_pct", 0), ("F/B drift px", "fb_drift_px", 1)]
    flann_headers, flann_table = [], []
    for variant in ("default", "3000"):
        headers, table = tables("flann", ["BF"] + [f"FLANN-{c}" for c in FLANN_CHECKS], flann_columns, variant)
        if table:
            flann_headers = headers
            flann_table += [[f"{row[0]} ({variant})"] + row[1:] for row in table]
    ratio_columns = [("Survivors", "survivors", 0), ("Correct", "correct", 0), ("Precision %", "precision_pct", 0),
                     ("Stability px", "stability_px", 2), ("F/B drift px", "fb_drift_px", 1), ("Coverage %", "coverage_pct", 0)]
    ratio_headers, ratio_table = tables("ratio", ["0.75"] + [f"{r:.2f}" for r in MATCH_RATIOS if r != BASELINE_RATIO],
                                        ratio_columns)
    ransac_columns = [("Re-scored inliers", "rescored_inliers", 0), ("Coverage %", "coverage_pct", 0),
                      ("Stability px", "stability_px", 2), ("F/B drift px", "fb_drift_px", 1), ("Fit ms", "time_ms", 1)]
    ransac_headers, ransac_table = tables("ransac", [n for n, _, _ in RANSAC_CONFIGS], ransac_columns)
    print_table("Matching: brute force vs FLANN", flann_headers, flann_table)
    print_table("Matching: ratio sweep", ratio_headers, ratio_table)
    print_table("Matching: RANSAC options", ransac_headers, ransac_table)
    video_headers, video_table = tables("video_ransac", [n for n, _, _ in VIDEO_RANSAC_CONFIGS], ransac_columns, tally=True)
    if video_table:
        print_table("Matching: RANSAC options on the video (affine)", video_headers, video_table)

    def image(name):
        return markdown_image(out_dir, os.path.join(out_dir, name), name)

    sections = [
        ("Decisions", decision_table + "\n\nCLEAR = better (or worse) by more than the noise on at least two pairs, and "
                      "never the other way. SMALL = within noise or the practical minimum, so it is a judgement call. "
                      "MIXED = better on some metrics or pairs and worse on others."),
        ("How the verdicts are decided", "\n".join([
            "- An option beats the baseline on a metric only if the improvement exceeds **both** the noise **and** a practical "
            "minimum: 10% for counts, 20% for time, 1 px for drift and stability.",
            "- **Noise**: for stability and drift, the interquartile range across 6 batches of 8 bootstrap resamples; for time, the "
            "min-max spread over the timed runs; for counts, none (only the practical minimum applies).",
            "- **Stability** is the spread of image A's four projected corners when a random 20% of the matches is left out "
            "and the homography refitted. `cv2.findHomography` is deterministic, so repeating it would show no noise.",
            "- **Correct matches** reproject within 3.5 px of a reference homography fitted with the previous default settings "
            "(ratio 0.75, RANSAC at 3.5 px). This favours the defaults slightly, so read precision with that in mind. "
            "Inliers are re-scored at a common 3.5 px so methods with different internal thresholds can be compared.",
            "- Only three real pairs are used, so a verdict is a consistent direction across pairs, not a statistical test.",
            "- Tables show the median over the pairs; the CSV has every pair.",
        ])),
        ("1. Brute force vs FLANN", markdown_table(flann_headers, flann_table) + "\n\n" + image("flann_vs_bf.png")
         + "\n\n" + image("flann_tradeoff.png")
         + "\n\nThe second chart shows the trade-off for each pair at the detector's natural keypoint count (the pipeline "
           "setting): matching time on the left, and correct matches as a percentage of brute force on the right. Brute "
           "force costs time only on the larger pairs, because its cost grows with the square of the keypoint count; "
           "below about 10k descriptors per image it is faster than FLANN."
         + "\n\nFLANN is approximate and run-to-run variable. It uses a KD-tree for SIFT and an LSH index for ORB and AKAZE. "
           "`default` is the detector's natural keypoint count (the pipeline setting); `3000` is capped to the strongest 3000."),
        ("2. Ratio-test sweep", markdown_table(ratio_headers, ratio_table) + "\n\n" + image("ratio_sweep.png")
         + "\n\nThe shaded bands on the stability panel are each detector's range of ratios that can't be told apart from 0.75 "
           "(stability and drift within noise). A wide band means the exact ratio hardly matters."),
        ("3. RANSAC options", markdown_table(ransac_headers, ransac_table) + "\n\n" + image("ransac_options.png")),
        ("One worked example", "The numbers above carry the comparison; these two images illustrate it, for the previous "
         "default (`RANSAC@3.5`), the winner (`USAC_DEFAULT@3.5`) and a contrast (`USAC_MAGSAC@3.5`).\n\n"
         "- **Stability** (data_1): where image A's corners land for the full fit (bold) and for 30 resamples that each leave "
         "out 20% of the matches (faint). Tight outlines mean the homography is well determined; scatter means it is not. "
         "Wild outliers are clipped to a window around B.\n"
         "- **Panorama** (data_2): the full pipeline with only the RANSAC method swapped. The finished mosaics are almost "
         "identical, so the benefit is in how well-determined the geometry is, not in a visible difference.\n\n"
         + "\n\n".join(image(os.path.basename(f)) for f in demo_files)),
    ]
    if video_table:
        sections.append(("4. RANSAC options on the video (affine path)", markdown_table(video_headers, video_table)
                         + "\n\n" + image("video_ransac_options.png")
                         + "\n\nThe video pipeline fits affine transforms between consecutive keyframes (a projective chain "
                           "blows up on this video), so this compares the methods `cv2.estimateAffine2D` accepts, over every "
                           "consecutive keyframe pair (the table shows the median; the last column counts the pairs where the "
                           "option is clearly better, clearly worse, or the same). The rule for CLEAR was designed for three "
                           "pairs and requires that no pair goes the other way, so with many pairs read the tally as well as "
                           "the verdict."))
    path = os.path.join(out_dir, "summary.md")
    write_summary(path, "Matching-stage benchmark: matcher, ratio test and RANSAC", sections, runs)
    return path


def run_matching_benchmark(datasets: Sequence[BenchmarkDataset], runs: int, out_dir: str, run_id: str) -> None:
    out_dir = ensure_dir(os.path.join(out_dir, "matching", run_id))
    pairs = build_image_pairs(datasets)
    if not pairs:
        print("[matching] No image datasets available")
        return
    print(">>> Matching benchmark")
    contexts = [c for pair in pairs for detector in MATCHING_DETECTORS
                if (c := build_matching_context(pair, detector)) is not None]
    rows = run_ratio_benchmark(contexts, runs) + run_ransac_benchmark(contexts, runs) + run_flann_benchmark(contexts, runs)
    video_contexts = [c for dataset in datasets if dataset.is_video for pair in video_pairs(dataset)
                      for detector in MATCHING_DETECTORS if (c := build_matching_context(pair, detector, affine=True)) is not None]
    rows += run_video_ransac_benchmark(video_contexts, runs)
    matching_charts(rows, out_dir)
    demo_files = ransac_example_images(contexts, rows, datasets, out_dir)
    write_csv(os.path.join(out_dir, "results.csv"), rows)
    print(f"[matching] Wrote {matching_summary(rows, out_dir, runs, demo_files)}")


# ---------------------------------------------------------------------------
# Benchmark 5: video keyframe selection (feature homography vs optical flow)
# ---------------------------------------------------------------------------

TRACK_WIDTH = 640  # Optical-flow methods work on grayscale frames this wide
KEYFRAME_MIN_RATIO = stitcher_pipeline.VIDEO_KEYFRAME_MIN_DISPLACEMENT_RATIO
KEYFRAME_MAX_RATIO = 0.45  # perform_optical_displacement_filter's default upper limit
MAX_KEYFRAMES = 15  # perform_optical_displacement_filter's default cap


@dataclass(frozen=True)
class KeyframeMethod:
    name: str
    kind: str  # geometric (the pipeline's filter) | lk_direct | lk_chained | dis_chained
    step: int  # Raw frames between the frames it looks at; 0 means the pipeline's own sampled frames


KEYFRAME_METHODS = (
    KeyframeMethod("akaze_homography", "geometric", 0),
    KeyframeMethod("lk_sampled", "lk_direct", 0),
    KeyframeMethod("lk_dense_1", "lk_chained", 1),
    KeyframeMethod("lk_dense_3", "lk_chained", 3),
    KeyframeMethod("dis_dense_3", "dis_chained", 3),
)
KEYFRAME_BASELINE = KEYFRAME_METHODS[0].name
COLOURS.update({"akaze_homography": "#0072B2", "lk_sampled": "#E69F00", "lk_dense_1": "#009E73",
                "lk_dense_3": "#56B4E9", "dis_dense_3": "#CC79A7"})


@dataclass
class VideoContext:
    path: str
    sampled_indices: List[int]  # Raw frame index of each frame the pipeline samples
    sampled_frames: List[np.ndarray]  # Exactly what the pipeline's filter receives
    grays: Dict[int, np.ndarray]  # Raw frame index -> tracking image, for every frame up to the last sampled one
    scale: float  # Pipeline frame width / tracking frame width

    @property
    def span_end(self) -> int:
        return self.sampled_indices[-1]


@dataclass
class KeyframeRow:
    method: str
    keyframes: int
    uncapped_keyframes: int
    runtime_ms: float
    runtime_min_ms: float
    runtime_max_ms: float
    frames_processed: int
    ms_per_frame: float
    lost_steps: int
    pairs: int
    linkable_pairs: int
    linkable_pct: float
    median_overlap_pct: float
    min_overlap_pct: float
    in_band_pct: float
    shift_error_px: float
    sharpness_ratio: float
    mosaic_status: str
    mosaic_ms: float
    mosaic_mpix: float
    mosaic_coverage_pct: float
    mosaic_sharpness: float


@dataclass
class KeyframePairRow:
    method: str
    pair: int
    frame_a: int
    frame_b: int
    gap_frames: int
    inliers: int
    linkable: bool
    reference_shift_px: float
    reference_shift_ratio: float
    overlap_pct: float
    in_band: bool
    estimated_shift_px: float
    shift_error_px: float


@dataclass
class LinkMeasure:
    inliers: int
    shift_px: float
    overlap_pct: float
    linkable: bool


def sampled_frame_indices(total_frames: int) -> List[int]:
    step = VIDEO_FRAME_STEP
    if total_frames > 0 and (total_frames // step) > stitcher_pipeline.VIDEO_MAX_FRAMES:
        step = max(1, total_frames // stitcher_pipeline.VIDEO_MAX_FRAMES)
    return list(range(0, total_frames, step))[:stitcher_pipeline.VIDEO_MAX_FRAMES]


# Decode the wanted raw frames (sequentially: seeking in an mp4 isn't frame-accurate), sized like the pipeline's frames.
def decode_frames(path: str, indices: Sequence[int], max_width: int) -> Dict[int, np.ndarray]:
    wanted = set(indices)
    frames: Dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(path)
    try:
        for index in range(max(wanted) + 1):
            if not cap.grab():
                break
            if index in wanted:
                ok, frame = cap.retrieve()
                if ok:
                    frames[index] = resize_image(frame, max_width) if frame.shape[1] > max_width else frame
    finally:
        cap.release()
    return frames


def load_video_context(data_dir: str) -> VideoContext:
    folder = os.path.join(data_dir, "data_3")
    path = find_video_file(folder)
    if path is None:
        raise FileNotFoundError(f"No video found in {folder}")
    cap = cv2.VideoCapture(path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    sampled_frames = load_video(folder, frame_step=VIDEO_FRAME_STEP, max_frames=stitcher_pipeline.VIDEO_MAX_FRAMES,
                                max_width=stitcher_pipeline.VIDEO_MAX_WIDTH)
    sampled_indices = sampled_frame_indices(total_frames)
    if len(sampled_indices) != len(sampled_frames):
        raise RuntimeError(f"Could not reproduce the pipeline's frame sampling: {len(sampled_indices)} vs {len(sampled_frames)}")

    grays: Dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(path)
    try:
        for index in range(sampled_indices[-1] + 1):
            ok, frame = cap.read()
            if not ok:
                break
            grays[index] = cv2.cvtColor(resize_image(frame, TRACK_WIDTH), cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()
    return VideoContext(path, sampled_indices, sampled_frames, grays, sampled_frames[0].shape[1] / TRACK_WIDTH)


def tracking_frames(ctx: VideoContext, step: int) -> List[Tuple[int, np.ndarray]]:
    indices = ctx.sampled_indices if step == 0 else list(range(0, ctx.span_end + 1, step))
    if indices[-1] != ctx.span_end:
        indices = indices + [ctx.span_end]
    return [(i, ctx.grays[i]) for i in indices]


# Runs one method; returns the uncapped selection. Shifts are converted to the pipeline's frame size.
def select_keyframes(method: KeyframeMethod, ctx: VideoContext) -> flow_keyframes.FlowSelection:
    min_ratio, max_ratio = KEYFRAME_MIN_RATIO, KEYFRAME_MAX_RATIO
    if method.kind == "geometric":
        with contextlib.redirect_stdout(io.StringIO()):
            chosen = stitcher_pipeline.perform_optical_displacement_filter(
                ctx.sampled_frames, method=stitcher_pipeline.DEFAULT_DETECTOR, min_displacement_ratio=min_ratio,
                max_displacement_ratio=max_ratio, max_keyframes=10 ** 6)
        position = {id(frame): i for i, frame in enumerate(ctx.sampled_frames)}
        return flow_keyframes.FlowSelection([ctx.sampled_indices[position[id(f)]] for f in chosen],
                                            frames_processed=len(ctx.sampled_frames))

    frames = tracking_frames(ctx, method.step)
    if method.kind == "lk_direct":
        selection = flow_keyframes.select_by_direct_estimate(frames, flow_keyframes.estimate_lk_affine, min_ratio, max_ratio)
    elif method.kind == "lk_chained":
        selection = flow_keyframes.select_by_chained_motion(frames, flow_keyframes.estimate_lk_affine, min_ratio)
    else:
        selection = flow_keyframes.select_by_chained_motion(
            frames, flow_keyframes.make_dense_flow_estimator(), min_ratio)
    selection.shift_px = {i: s * ctx.scale for i, s in selection.shift_px.items()}
    return selection


# How a later keyframe sits against an earlier one, measured with AKAZE and the affine fit the video pipeline stitches with.
# This is the same reference for every method.
def measure_link(earlier: np.ndarray, later: np.ndarray) -> LinkMeasure:
    result = features.estimate_homography(
        later, earlier, method=stitcher_pipeline.DEFAULT_DETECTOR, estimate_affine_only=True,
        ransac_method=stitcher_pipeline.DEFAULT_RANSAC_METHOD)
    linkable = result.H is not None and result.num_inliers >= MIN_INLIERS
    if result.H is None:
        return LinkMeasure(0, NAN, NAN, False)
    height, width = earlier.shape[:2]
    quad = warping.project_image_corners(later.shape[:2], result.H).astype(np.float32)
    frame_quad = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    area, _ = cv2.intersectConvexConvex(quad, frame_quad)
    return LinkMeasure(result.num_inliers, warping.centre_shift(result.H, later.shape[:2]),
                       float(area) / (width * height) * 100.0, linkable)


def keyframe_mosaic(frames: List[np.ndarray]):
    started = time.perf_counter()
    try:
        mosaic = stitcher_pipeline.mosaic_images(
            frames, method=stitcher_pipeline.DEFAULT_DETECTOR, anchor_mode="center", blend_mode="multiband",
            use_gain_compensation=True, affine_regularization=True)
        return "OK", mosaic, (time.perf_counter() - started) * 1000.0
    except (RuntimeError, cv2.error, ValueError) as error:
        return f"FAILED: {str(error).strip().splitlines()[0][:100]}", None, (time.perf_counter() - started) * 1000.0


def evaluate_keyframes(method: KeyframeMethod, selection: flow_keyframes.FlowSelection, timing: Timing,
                       frames: Dict[int, np.ndarray], links: dict, pool_sharpness: float,
                       out_dir: str) -> Tuple[KeyframeRow, List[KeyframePairRow], Optional[np.ndarray]]:
    kept = stitcher_pipeline.limit_keyframe_count(selection.indices, MAX_KEYFRAMES)
    previous_before_cap = dict(zip(selection.indices[1:], selection.indices[:-1]))
    diagonal = float(np.hypot(*frames[kept[0]].shape[:2]))
    min_shift, max_shift = KEYFRAME_MIN_RATIO * diagonal, KEYFRAME_MAX_RATIO * diagonal

    pair_rows: List[KeyframePairRow] = []
    for number, (a, b) in enumerate(zip(kept[:-1], kept[1:]), start=1):
        if (a, b) not in links:
            links[(a, b)] = measure_link(frames[a], frames[b])
        link = links[(a, b)]
        estimated = selection.shift_px.get(b, NAN) if previous_before_cap.get(b) == a else NAN
        error = abs(estimated - link.shift_px) if link.linkable and np.isfinite(estimated) else NAN
        in_band = link.linkable and min_shift <= link.shift_px <= max_shift
        pair_rows.append(KeyframePairRow(
            method.name, number, a, b, b - a, link.inliers, link.linkable, link.shift_px, link.shift_px / diagonal,
            link.overlap_pct if link.linkable else 0.0, in_band, estimated, error))

    overlaps = [r.overlap_pct for r in pair_rows]
    # The shift estimate is judged on every pair the method itself chose, not just the pairs left after the cap
    errors = []
    for a, b in zip(selection.indices[:-1], selection.indices[1:]):
        estimated = selection.shift_px.get(b, NAN)
        if not np.isfinite(estimated):
            continue
        if (a, b) not in links:
            links[(a, b)] = measure_link(frames[a], frames[b])
        if links[(a, b)].linkable:
            errors.append(abs(estimated - links[(a, b)].shift_px))
    sharpness = float(np.mean([laplacian_variance(to_gray_float(frames[i])) for i in kept])) / max(pool_sharpness, 1e-6)

    status, mosaic, mosaic_ms = keyframe_mosaic([frames[i] for i in kept])
    height, width = mosaic.shape[:2] if mosaic is not None else (0, 0)
    row = KeyframeRow(
        method.name, len(kept), len(selection.indices), timing.median_ms, timing.min_ms, timing.max_ms,
        selection.frames_processed, timing.median_ms / max(selection.frames_processed, 1), selection.lost_steps,
        len(pair_rows), sum(r.linkable for r in pair_rows),
        sum(r.linkable for r in pair_rows) / max(len(pair_rows), 1) * 100.0,
        float(np.median(overlaps)) if overlaps else NAN, float(np.min(overlaps)) if overlaps else NAN,
        sum(r.in_band for r in pair_rows) / max(len(pair_rows), 1) * 100.0,
        float(np.median(errors)) if errors else NAN, sharpness, status, mosaic_ms, width * height / 1e6,
        coverage_percent(mosaic) if mosaic is not None else NAN,
        comparable_sharpness(mosaic) if mosaic is not None else NAN)
    save_keyframe_strip_visual([frames[i] for i in kept], os.path.join(out_dir, f"keyframes_{method.name}.png"))
    if mosaic is not None:
        save_image(os.path.join(out_dir, f"mosaic_{method.name}.png"), mosaic)
    return row, pair_rows, mosaic


def method_bar(ax, rows: Sequence[KeyframeRow], attribute: str, ylabel: str, title: str, log: bool = False,
               errors: Optional[Tuple[Sequence[float], Sequence[float]]] = None) -> None:
    names = [r.method for r in rows]
    values = [getattr(r, attribute) for r in rows]
    values = [0.0 if v is None or not np.isfinite(v) else v for v in values]
    yerr = None
    if errors:
        yerr = [np.maximum(np.array(values) - np.array(errors[0]), 0), np.maximum(np.array(errors[1]) - np.array(values), 0)]
    ax.bar(names, values, color=[COLOURS[n] for n in names], yerr=yerr, capsize=3)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    if log:
        ax.set_yscale("log")


def keyframe_charts(rows: Sequence[KeyframeRow], pair_rows: Sequence[KeyframePairRow], ctx: VideoContext,
                    out_dir: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    method_bar(axes[0, 0], rows, "runtime_ms", "ms (median; bars: min-max)", "Selection runtime", log=True,
               errors=([r.runtime_min_ms for r in rows], [r.runtime_max_ms for r in rows]))
    method_bar(axes[0, 1], rows, "keyframes", "keyframes", f"Keyframes selected (cap {MAX_KEYFRAMES})")
    method_bar(axes[0, 2], rows, "linkable_pct", "% of consecutive pairs", f"Pairs AKAZE can link (>= {MIN_INLIERS} inliers)")
    method_bar(axes[1, 0], rows, "median_overlap_pct", "% of frame area", "Median overlap of consecutive keyframes")
    method_bar(axes[1, 1], rows, "shift_error_px", "px", "Shift estimate error vs AKAZE reference (median)")
    method_bar(axes[1, 2], rows, "sharpness_ratio", "Laplacian variance vs all sampled frames", "Keyframe sharpness")
    axes[1, 2].axhline(1.0, color="grey", linestyle=":")
    save_figure(fig, os.path.join(out_dir, "summary_bars.png"))

    fig, ax = plt.subplots(figsize=(12, 3 + 0.4 * len(rows)))
    for level, row in enumerate(rows):
        indices = [ctx.sampled_indices[0]] + [r.frame_b for r in pair_rows if r.method == row.method]
        ax.scatter(indices, [level] * len(indices), marker="|", s=700, color=COLOURS[row.method])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r.method for r in rows])
    ax.set_xlabel("raw video frame")
    ax.set_title("Where each method puts its keyframes", fontsize=10)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.invert_yaxis()
    save_figure(fig, os.path.join(out_dir, "timeline.png"))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    series = {}
    for row in rows:
        selected = [r for r in pair_rows if r.method == row.method]
        series[row.method] = ([r.pair for r in selected], [r.overlap_pct for r in selected])
    line_sweep(ax, series, "consecutive keyframe pair", "overlap (% of frame area; 0 = AKAZE cannot link)",
               "Overlap between consecutive keyframes")
    save_figure(fig, os.path.join(out_dir, "overlap.png"))


def keyframe_summary(rows: Sequence[KeyframeRow], ctx: VideoContext,
                     out_dir: str, runs: int) -> str:
    headers = ["Method", "Keyframes (uncapped)", "Select ms (min-max)", "ms/frame", "Lost steps", "Linkable pairs",
               "Median / min overlap %", "In band %", "Shift err px", "Sharpness ratio"]
    table = [[r.method, f"{r.keyframes} ({r.uncapped_keyframes})", f"{r.runtime_ms:.0f} ({r.runtime_min_ms:.0f}-{r.runtime_max_ms:.0f})",
              fmt(r.ms_per_frame, 1), r.lost_steps, f"{r.linkable_pairs}/{r.pairs}",
              f"{fmt(r.median_overlap_pct, 0)} / {fmt(r.min_overlap_pct, 0)}", fmt(r.in_band_pct, 0),
              fmt(r.shift_error_px, 1), fmt(r.sharpness_ratio)] for r in rows]
    mosaic_headers = ["Method", "Mosaic", "Mosaic s", "Size Mpix", "Coverage %", "Sharpness"]
    mosaic_table = [[r.method, r.mosaic_status, fmt(r.mosaic_ms / 1000.0, 1), fmt(r.mosaic_mpix), fmt(r.mosaic_coverage_pct, 0),
                     fmt(r.mosaic_sharpness, 0)] for r in rows]
    print_table("Video keyframe selection", headers, table)
    print_table("Mosaic built from each method's keyframes", mosaic_headers, mosaic_table)

    base = next(r for r in rows if r.method == KEYFRAME_BASELINE)
    findings = []
    for r in rows:
        if r is base:
            continue
        findings.append(
            f"- **{r.method}** vs {base.method}: {base.runtime_ms / max(r.runtime_ms, 1e-6):.1f}x as fast "
            f"({r.runtime_ms:.0f} vs {base.runtime_ms:.0f} ms), {r.keyframes} vs {base.keyframes} keyframes, "
            f"{r.linkable_pairs}/{r.pairs} vs {base.linkable_pairs}/{base.pairs} pairs linkable, median overlap "
            f"{fmt(r.median_overlap_pct, 0)}% vs {fmt(base.median_overlap_pct, 0)}%, mosaic {r.mosaic_status} "
            f"({fmt(r.mosaic_mpix)} vs {fmt(base.mosaic_mpix)} Mpix).")

    capped = [r.method for r in rows if r.uncapped_keyframes > MAX_KEYFRAMES]
    if capped:
        findings.insert(0, f"- {', '.join(capped)} found more than {MAX_KEYFRAMES} keyframes, so the cap thinned them evenly. "
                           "Where that happens the cap, not the method, sets the final spacing and overlap.")

    def image(name):
        return markdown_image(out_dir, os.path.join(out_dir, name), name)

    sections = [
        ("How to read this", "\n".join([
            f"- **The task**: from the pipeline's video (`data_3`), choose the frames to mosaic. A new keyframe is wanted once the "
            f"camera has moved {KEYFRAME_MIN_RATIO:.0%} of the frame diagonal from the last one. {MAX_KEYFRAMES} keyframes is the cap "
            f"(spread evenly if a method finds more, so consecutive overlap then drops).",
            f"- **akaze_homography** is the current `perform_optical_displacement_filter` on the pipeline's {len(ctx.sampled_frames)} "
            f"sampled frames (every {ctx.sampled_indices[1]} raw frames). **lk_sampled** is the same loop with Lucas-Kanade flow "
            "and a similarity fit instead of AKAZE and a homography. **lk_dense_N** and **dis_dense_N** look at every Nth raw "
            "frame and accumulate the frame-to-frame motion since the last keyframe (sparse LK corners, or DIS dense flow "
            "sampled on a grid).",
            f"- All methods see the same stretch of video (frames 0 to {ctx.span_end}). Flow methods work on {TRACK_WIDTH}px grayscale "
            "frames, AKAZE on the pipeline's 1280px colour frames, so runtime includes that resolution difference. Video decoding "
            "is not timed.",
            f"- **Reference**: every consecutive keyframe pair is re-measured with AKAZE and the affine fit the video pipeline stitches "
            f"with. **Linkable** means at least {MIN_INLIERS} inliers (a pair the stitcher could chain). **Overlap** is the area the later frame "
            "covers of the earlier one (0 for unlinkable pairs). **In band** is a reference shift inside the intended "
            f"{KEYFRAME_MIN_RATIO:.0%}-{KEYFRAME_MAX_RATIO:.0%} of the diagonal. **Shift err** is how far the method's own shift "
            "estimate is from the reference (n/a for AKAZE, which is the reference).",
            "- **Lost steps** are motion estimates that failed. For the chained methods each one makes the accumulated shift an "
            "underestimate, so keyframes come later than intended.",
            "- **Sharpness ratio** is the mean Laplacian variance of the keyframes over that of all sampled frames; below 1 means "
            "blurrier frames were chosen.",
            "- AKAZE is the reference and is also the baseline's own measurer, so it is favoured on linkability. There is one video "
            "and no ground truth, and each mosaic is a single run.",
        ])),
        ("Findings", "\n".join(findings)),
        ("Keyframe selection", markdown_table(headers, table) + "\n\n" + image("summary_bars.png") + "\n\n"
         + image("timeline.png") + "\n\n" + image("overlap.png")),
        ("Mosaic from each method's keyframes", markdown_table(mosaic_headers, mosaic_table) + "\n\n" + image("mosaics.png")),
        ("Keyframe strips", "\n\n".join(f"**{r.method}**\n\n{image(f'keyframes_{r.method}.png')}" for r in rows)),
    ]
    path = os.path.join(out_dir, "summary.md")
    write_summary(path, "Video keyframe benchmark: feature homography vs optical flow", sections, runs)
    return path


def run_keyframe_benchmark(data_dir: str, runs: int, out_dir: str, run_id: str) -> None:
    out_dir = ensure_dir(os.path.join(out_dir, "keyframes", run_id))
    print(">>> Keyframe benchmark")
    ctx = load_video_context(data_dir)
    print(f"  {len(ctx.sampled_frames)} sampled frames, tracking frames 0-{ctx.span_end}")

    selections: Dict[str, Tuple[flow_keyframes.FlowSelection, Timing]] = {}
    for method in KEYFRAME_METHODS:
        selection, timing = measure(lambda m=method: select_keyframes(m, ctx), runs)
        selections[method.name] = (selection, timing)
        print(f"  {method.name}: {len(selection.indices)} keyframes, {timing.median_ms:.0f} ms, "
              f"{selection.lost_steps} lost steps")

    needed = {i for selection, _ in selections.values() for i in selection.indices}
    frames = decode_frames(ctx.path, sorted(needed | set(ctx.sampled_indices)), stitcher_pipeline.VIDEO_MAX_WIDTH)
    pool_sharpness = float(np.mean([laplacian_variance(to_gray_float(f)) for f in ctx.sampled_frames]))

    links: dict = {}
    rows: List[KeyframeRow] = []
    pair_rows: List[KeyframePairRow] = []
    mosaics: List[np.ndarray] = []
    for method in KEYFRAME_METHODS:
        selection, timing = selections[method.name]
        row, pairs, mosaic = evaluate_keyframes(method, selection, timing, frames, links, pool_sharpness, out_dir)
        rows.append(row)
        pair_rows += pairs
        caption = f"{method.name}: {row.keyframes} keyframes, {row.mosaic_status}"
        mosaics.append(label(resize_to_height(mosaic, 600), caption) if mosaic is not None
                       else label(placeholder(600, row.mosaic_status), caption))
        print(f"  evaluated {method.name}: {row.linkable_pairs}/{row.pairs} linkable, mosaic {row.mosaic_status}")

    save_image(os.path.join(out_dir, "mosaics.png"), vstack_to_width(mosaics, 1600))
    keyframe_charts(rows, pair_rows, ctx, out_dir)
    write_csv(os.path.join(out_dir, "results.csv"), rows)
    write_csv(os.path.join(out_dir, "pairs.csv"), pair_rows)
    print(f"[keyframes] Wrote {keyframe_summary(rows, ctx, out_dir, runs)}")


# ---------------------------------------------------------------------------
# Command line interface
# ---------------------------------------------------------------------------

def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark feature detectors, blending methods and stitchers.")
    parser.add_argument("benchmark", choices=("features", "blending", "matching", "stitchers", "keyframes", "all"))
    parser.add_argument("--data-dir", default="data", help="Root folder containing data_1, data_2 and data_3.")
    parser.add_argument("--out-dir", default="benchmarks", help="Folder the results are written to (each run gets a timestamped subfolder per benchmark).")
    parser.add_argument("--runs", type=int, default=5, help="Timed runs per measurement (after one warm-up).")
    return parser


# Each run writes to its own timestamped folder, so runs on a machine can be compared. One id is shared by `all`.
def new_run_id() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H%M%S")


def main() -> None:
    args = build_argument_parser().parse_args()
    ensure_dir(args.out_dir)
    run_id = new_run_id()
    selected = {"features", "blending", "matching", "stitchers", "keyframes"} if args.benchmark == "all" else {args.benchmark}

    image_datasets = load_image_datasets(args.data_dir)
    if selected & {"features", "blending", "matching"} and not image_datasets:
        raise SystemExit(f"No image datasets found under {args.data_dir}")

    if "features" in selected:
        run_feature_benchmark(image_datasets, args.runs, args.out_dir, run_id)
    if "blending" in selected:
        run_blending_benchmark(image_datasets, args.runs, args.out_dir, run_id)
    if "matching" in selected:
        run_matching_benchmark(image_datasets + [load_video_dataset(args.data_dir)], args.runs, args.out_dir, run_id)
    if "stitchers" in selected:
        run_stitchers_benchmark(image_datasets + [load_video_dataset(args.data_dir)], args.runs, args.out_dir, run_id)
    if "keyframes" in selected:
        run_keyframe_benchmark(args.data_dir, args.runs, args.out_dir, run_id)


if __name__ == "__main__":
    main()


#Note - add timestamp to filenames