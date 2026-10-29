"""
Feature Detection, Blending, and Stitcher Benchmarking
---
This module runs three benchmarks over the project's datasets and writes the
results (CSV, charts, images and a markdown summary) to a benchmarks folder:

  features   SIFT vs ORB vs AKAZE on real image pairs
  blending   overwrite vs feather vs multiband blending on identical warped inputs
  stitchers  the custom pipeline vs OpenCV's Stitcher (PANORAMA and SCANS modes)

The algorithms under test live in features.py, warping.py and stitcher_pipeline.py;
this file holds the harness: datasets, timing, metrics, charts and reports.
"""

import argparse
import csv
import dataclasses
import datetime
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
import stitcher_pipeline
import warping
from media_io import load_images_from_folder, load_video, save_keyframe_strip_visual

DETECTORS = ("SIFT", "ORB", "AKAZE")
BLEND_METHODS = ("overwrite", "feather", "multiband")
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
                    return stitcher_pipeline.mosaic_images(dataset.images, method=detector), ""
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
        ("End-to-end panoramas", markdown_table(e2e_headers, e2e_table) + "\n\n" + images("panorama_")),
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
    group: str  # main (3 methods x gain off/on) or levels_sweep (multiband, gain on)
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
    return warping.blend_multiband_pyramid(imgs, masks, num_levels=levels)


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
        rows.append(BlendRow(dataset.name, group, method, gain, levels if method == "multiband" else 0, seam_visibility,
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
    print_table("Blending: methods x gain compensation", headers, main_rows)
    print_table("Blending: multiband levels sweep (gain on)", headers, sweep_rows)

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


def run_custom(dataset: BenchmarkDataset):
    try:
        return "OK", stitcher_pipeline.mosaic_images(dataset.images, method=stitcher_pipeline.DEFAULT_DETECTOR, blend_mode="multiband",
                                                     use_gain_compensation=True, **dataset.pipeline_kwargs)
    except (RuntimeError, cv2.error, ValueError) as error:
        return f"FAILED: {str(error).strip().splitlines()[0][:100]}", None


def run_opencv(dataset: BenchmarkDataset, mode: int):
    stitcher = cv2.Stitcher_create(mode)
    status, panorama = stitcher.stitch(dataset.images)
    name = OPENCV_STATUS_NAMES.get(status, f"STATUS_{status}")
    return name, panorama if status == cv2.Stitcher_OK else None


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


# Register an OpenCV output onto the custom output, then compare them in the area both cover.
def align_and_compare(custom: np.ndarray, opencv_out: np.ndarray, dataset: str, mode: str, out_dir: str) -> AlignmentResult:
    scale_o = min(1.0, ALIGN_MAX_WIDTH / opencv_out.shape[1])
    scale_c = min(1.0, ALIGN_MAX_WIDTH / custom.shape[1])
    small_o = cv2.resize(opencv_out, None, fx=scale_o, fy=scale_o, interpolation=cv2.INTER_AREA)
    small_c = cv2.resize(custom, None, fx=scale_c, fy=scale_c, interpolation=cv2.INTER_AREA)
    result = features.estimate_homography(small_o, small_c, method="SIFT")
    if result.H is None or result.num_inliers < MIN_INLIERS:
        return AlignmentResult("alignment failed", result.num_inliers, result.rmse)

    to_small_o = np.diag([scale_o, scale_o, 1.0])
    from_small_c = np.diag([1 / scale_c, 1 / scale_c, 1.0])
    homography = from_small_c @ result.H @ to_small_o
    aligned, aligned_mask = warping.warp_image_with_mask(opencv_out, homography, (custom.shape[1], custom.shape[0]))

    # Only pixels where OpenCV's output has content count: its own black borders (e.g. the curved spherical edge) are not image
    content = cv2.erode(valid_pixels(opencv_out).astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
    aligned_content = cv2.warpPerspective(content, homography, (custom.shape[1], custom.shape[0]), flags=cv2.INTER_NEAREST)
    region = (aligned_mask > 0) & (aligned_content > 0) & valid_pixels(custom)
    region = cv2.erode(region.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    if region.sum() < CROP_SIZE * CROP_SIZE:
        return AlignmentResult("alignment failed (no overlap)", result.num_inliers, result.rmse)

    # Both stitchers apply their own gain compensation, so match the per-channel mean/std inside the region
    normalised = aligned.astype(np.float32)
    for channel in range(3):
        mean_a, std_a = normalised[..., channel][region].mean(), normalised[..., channel][region].std()
        mean_c, std_c = custom[..., channel][region].mean(), custom[..., channel][region].std()
        normalised[..., channel] = (normalised[..., channel] - mean_a) * (std_c / max(std_a, 1e-6)) + mean_c
    normalised = np.clip(normalised, 0, 255).astype(np.uint8)

    gray_c, gray_a = to_gray_float(custom), to_gray_float(normalised)
    difference = cv2.GaussianBlur(np.abs(gray_c - gray_a), (0, 0), 2)
    ssim = float(ssim_map(gray_c, gray_a)[region].mean())
    texture = cv2.Laplacian(gray_c, cv2.CV_32F) ** 2
    windows = choose_alignment_windows(difference, texture, region)
    vmax = max(float(np.percentile(difference[region], 99)), 8.0)

    faded = cv2.addWeighted(custom, 0.4, np.full_like(custom, 255), 0.6, 0)
    overlay = np.where(region[..., None], cv2.addWeighted(heatmap(difference, vmax), 0.8, faded, 0.2, 0), faded)
    view_scale = min(1.0, 2400 / custom.shape[1])
    view = cv2.resize(overlay, None, fx=view_scale, fy=view_scale, interpolation=cv2.INTER_AREA)
    crop_rows = []
    for number, (kind, x, y) in enumerate(windows, start=1):
        half = CROP_SIZE // 2
        cv2.rectangle(view, (int((x - half) * view_scale), int((y - half) * view_scale)),
                      (int((x + half) * view_scale), int((y + half) * view_scale)), (255, 255, 255), 3)
        cv2.putText(view, str(number), (int((x - half) * view_scale) + 6, int((y - half) * view_scale) + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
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

    return AlignmentResult("ok", result.num_inliers, result.rmse, float(region.sum() / max(valid_pixels(custom).sum(), 1) * 100.0), float(np.abs(gray_c - gray_a)[region].mean()), ssim)


def run_stitchers_dataset(dataset: BenchmarkDataset, runs: int, out_dir: str) -> List[StitcherRow]:
    print(f"  stitchers {dataset.name} ({len(dataset.images)} images)")
    outputs: Dict[str, Tuple[str, Optional[np.ndarray], Timing]] = {}
    runners = {"custom": lambda: run_custom(dataset)}
    runners.update({mode: (lambda m=cv: run_opencv(dataset, m)) for mode, cv in OPENCV_MODES.items()})
    for name, runner in runners.items():
        (status, panorama), timing = measure(runner, runs)
        outputs[name] = (status, panorama, timing)
        print(f"    {name}: {status}, {timing.median_ms:.0f} ms")
        if panorama is not None:
            save_image(os.path.join(out_dir, f"{dataset.name}_{name}.png"), panorama)

    if dataset.is_video:
        save_keyframe_strip_visual(dataset.images, os.path.join(out_dir, f"{dataset.name}_keyframes.png"))

    panels = []
    for name, (status, panorama, timing) in outputs.items():
        caption = f"{name}: {timing.median_ms / 1000:.1f}s, {status}"
        panels.append(label(resize_to_height(panorama, 600), caption) if panorama is not None
                      else label(placeholder(600, status), caption))
    save_image(os.path.join(out_dir, f"{dataset.name}_comparison.png"), hstack_to_height(panels, panels[0].shape[0]))

    rows = []
    custom_output = outputs["custom"][1]
    for name, (status, panorama, timing) in outputs.items():
        registration, compositing = opencv_resolutions(OPENCV_MODES[name]) if name in OPENCV_MODES else (float("nan"),) * 2
        alignment = AlignmentResult("n/a")
        if name in OPENCV_MODES and panorama is not None and custom_output is not None:
            alignment = align_and_compare(custom_output, panorama, dataset.name, name, out_dir)
            print(f"    alignment {name}: {alignment.status}, SSIM {fmt(alignment.ssim)}")
        elif name in OPENCV_MODES:
            alignment = AlignmentResult("skipped (no output to compare)")
        height, width = panorama.shape[:2] if panorama is not None else (0, 0)
        rows.append(StitcherRow(
            dataset.name, name, status, timing.median_ms, timing.min_ms, timing.max_ms, width, height,
            coverage_percent(panorama) if panorama is not None else float("nan"),
            comparable_sharpness(panorama) if panorama is not None else float("nan"),
            registration, compositing, alignment.status, alignment.inliers, alignment.rmse, alignment.region_pct,
            alignment.mean_abs_diff, alignment.ssim
        ))
    return rows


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
    headers = ["Dataset", "Stitcher", "Status", "Runtime ms (min-max)", "Size", "Coverage %", "Sharpness (Lap. var)"]
    table = [[r.dataset, r.stitcher, r.status, f"{r.runtime_ms:.0f} ({r.runtime_min_ms:.0f}-{r.runtime_max_ms:.0f})",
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
# Command line interface
# ---------------------------------------------------------------------------

def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark feature detectors, blending methods and stitchers.")
    parser.add_argument("benchmark", choices=("features", "blending", "stitchers", "all"))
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
    selected = {"features", "blending", "stitchers"} if args.benchmark == "all" else {args.benchmark}

    image_datasets = load_image_datasets(args.data_dir)
    if selected & {"features", "blending"} and not image_datasets:
        raise SystemExit(f"No image datasets found under {args.data_dir}")

    if "features" in selected:
        run_feature_benchmark(image_datasets, args.runs, args.out_dir, run_id)
    if "blending" in selected:
        run_blending_benchmark(image_datasets, args.runs, args.out_dir, run_id)
    if "stitchers" in selected:
        run_stitchers_benchmark(image_datasets + [load_video_dataset(args.data_dir)], args.runs, args.out_dir, run_id)


if __name__ == "__main__":
    main()


#Note - add timestamp to filenames