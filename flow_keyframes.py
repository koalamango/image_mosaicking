"""
Optical-flow Keyframe Selection
---
Alternatives to stitcher_pipeline.perform_optical_displacement_filter, which measures camera movement with a full
feature detect / match / RANSAC pass per candidate frame. The selectors here measure the movement with optical flow
instead. Each works on small grayscale frames and a motion estimator that maps a frame onto the next
(`estimate(prev_gray, curr_gray) -> 3x3 matrix or None`):

  estimate_lk_affine         sparse Lucas-Kanade tracking of corners, then a robust similarity fit
  estimate_dense_flow_affine DIS dense flow sampled on a grid, then the same robust fit

  select_by_direct_estimate  candidate vs latest keyframe, like the pipeline's filter (works on sampled frames)
  select_by_chained_motion   frame-to-frame motion accumulated since the latest keyframe (works on dense frames)

They only select; the pipeline's defaults are unchanged. Frames are passed as (raw frame index, gray image) pairs.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from warping import affine_to_homography, centre_shift

MIN_TRACKED_POINTS = 15  # Matches stitcher_pipeline.MIN_INLIERS_FOR_RELIABLE_MATCH
MAX_CORNERS = 300
LK_WINDOW = (21, 21)
LK_PYRAMID_LEVELS = 4
LK_BACK_CHECK_PX = 1.0  # A track is kept only if tracking it backwards lands this close to where it started
FIT_THRESHOLD_PX = 2.0
FLOW_GRID = (24, 14)  # Columns x rows of points where dense flow is sampled

MotionEstimator = Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]]


@dataclass
class FlowSelection:
    indices: List[int]  # Raw frame indices of the keyframes (before any cap on their number)
    shift_px: Dict[int, float] = field(default_factory=dict)  # Estimated shift (in these frames' pixels) from the previous keyframe
    lost_steps: int = 0  # Motion estimates that failed (too few tracked points)
    frames_processed: int = 0


def fit_similarity(points_from: np.ndarray, points_to: np.ndarray) -> Optional[np.ndarray]:
    if len(points_from) < MIN_TRACKED_POINTS:
        return None
    affine, inliers = cv2.estimateAffinePartial2D(points_from, points_to, method=cv2.RANSAC,
                                                  ransacReprojThreshold=FIT_THRESHOLD_PX)
    if affine is None or int(inliers.sum()) < MIN_TRACKED_POINTS:
        return None
    return affine_to_homography(affine)


# Sparse flow: track corners from prev to curr (keeping only those that track back again), fit a similarity.
def estimate_lk_affine(prev_gray: np.ndarray, curr_gray: np.ndarray) -> Optional[np.ndarray]:
    corners = cv2.goodFeaturesToTrack(prev_gray, MAX_CORNERS, qualityLevel=0.01, minDistance=10)
    if corners is None:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    forward, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, corners, None,
                                                  winSize=LK_WINDOW, maxLevel=LK_PYRAMID_LEVELS, criteria=criteria)
    backward, back_status, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, forward, None,
                                                        winSize=LK_WINDOW, maxLevel=LK_PYRAMID_LEVELS, criteria=criteria)
    round_trip = np.linalg.norm((backward - corners).reshape(-1, 2), axis=1)
    keep = (status.ravel() == 1) & (back_status.ravel() == 1) & (round_trip < LK_BACK_CHECK_PX)
    return fit_similarity(corners.reshape(-1, 2)[keep], forward.reshape(-1, 2)[keep])


# Dense flow: DIS flow for every pixel, sampled on a regular grid and fitted the same way, so moving objects
# and flow outliers are rejected by RANSAC.
def make_dense_flow_estimator() -> MotionEstimator:
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def estimate(prev_gray: np.ndarray, curr_gray: np.ndarray) -> Optional[np.ndarray]:
        flow = dis.calc(prev_gray, curr_gray, None)
        height, width = prev_gray.shape
        xs = np.linspace(width * 0.05, width * 0.95, FLOW_GRID[0]).astype(int)
        ys = np.linspace(height * 0.05, height * 0.95, FLOW_GRID[1]).astype(int)
        grid_x, grid_y = np.meshgrid(xs, ys)
        points_from = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1).astype(np.float32)
        points_to = points_from + flow[grid_y.ravel(), grid_x.ravel()]
        return fit_similarity(points_from, points_to)

    return estimate


# Keyframe when a candidate has moved between min and max shift from the latest keyframe, like the pipeline's filter.
def select_by_direct_estimate(
    frames: Sequence[Tuple[int, np.ndarray]], estimate: MotionEstimator,
    min_displacement_ratio: float, max_displacement_ratio: float
) -> FlowSelection:
    shape = frames[0][1].shape
    diagonal = float(np.hypot(shape[1], shape[0]))
    min_shift, max_shift = min_displacement_ratio * diagonal, max_displacement_ratio * diagonal

    selection = FlowSelection([frames[0][0]], frames_processed=len(frames))
    latest = frames[0][1]
    for index, gray in frames[1:-1]:
        motion = estimate(latest, gray)
        if motion is None:
            selection.lost_steps += 1
            continue
        shift = centre_shift(motion, shape)
        if min_shift <= shift <= max_shift:
            selection.indices.append(index)
            selection.shift_px[index] = shift
            latest = gray
    close_selection(selection, frames[-1][0])
    return selection


# Keyframe once the motion accumulated frame by frame since the latest keyframe reaches the minimum shift.
# A step whose motion can't be estimated is counted as lost and adds nothing, so the shift is underestimated.
def select_by_chained_motion(
    frames: Sequence[Tuple[int, np.ndarray]], estimate: MotionEstimator, min_displacement_ratio: float
) -> FlowSelection:
    shape = frames[0][1].shape
    min_shift = min_displacement_ratio * float(np.hypot(shape[1], shape[0]))

    selection = FlowSelection([frames[0][0]], frames_processed=len(frames))
    accumulated = np.eye(3)
    for (_, prev_gray), (index, gray) in zip(frames[:-1], frames[1:]):
        step = estimate(prev_gray, gray)
        if step is None:
            selection.lost_steps += 1
            continue
        accumulated = step @ accumulated
        shift = centre_shift(accumulated, shape)
        if shift >= min_shift and index != frames[-1][0]:
            selection.indices.append(index)
            selection.shift_px[index] = shift
            accumulated = np.eye(3)
    close_selection(selection, frames[-1][0])
    return selection


# The final frame is always a keyframe, so the whole flight is covered
def close_selection(selection: FlowSelection, last_index: int) -> None:
    if len(selection.indices) == 1 or selection.indices[-1] != last_index:
        selection.indices.append(last_index)
