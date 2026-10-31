"""
Feature Detection, Matching, and Transform Estimation
---
This module detects image keypoints and computes descriptors using SIFT, ORB, or
AKAZE. It matches descriptors between images, filters ambiguous matches with
Lowe's ratio test, and uses RANSAC to estimate a homography or affine transform.
The result includes match inliers and a reprojection-error measurement for
assessing alignment quality.
"""

import time
import cv2
import numpy as np
from warping import affine_to_homography
from dataclasses import dataclass, field
from typing import Dict, Tuple, List, Optional, Sequence


# OpenCV's Python bindings do not expose this FLANN index constant.
FLANN_INDEX_KDTREE = 1
FLANN_INDEX_LSH = 6

MIN_MATCHES_FOR_TRANSFORM = 4

@dataclass
class MatchResult:
    detector_name: str
    keypoints1: Tuple[cv2.KeyPoint, ...]
    keypoints2: Tuple[cv2.KeyPoint, ...]
    raw_matches: List[cv2.DMatch]
    good_matches: List[cv2.DMatch]
    H: Optional[np.ndarray]
    inlier_mask: Optional[np.ndarray]
    num_inliers: int
    inlier_ratio: float
    rmse: float
    exec_time_ms: float
    stage_times_ms: Dict[str, float] = field(default_factory=dict)  # detect / match / ransac

# Create the selected feature detector and return its descriptor distance metric.
def create_detector(method: str = "SIFT", max_features: int = 3000):
    method = method.upper()
    if method == "SIFT":
        return cv2.SIFT_create(nfeatures=max_features), cv2.NORM_L2
    elif method == "AKAZE":
        return cv2.AKAZE_create(), cv2.NORM_HAMMING
    elif method == "ORB":
        return cv2.ORB_create(nfeatures=max_features), cv2.NORM_HAMMING
    else:
        raise ValueError(f"Unsupported detector: {method}. Choose SIFT, AKAZE, or ORB.")


# Convert the image to grayscale and compute keypoints and descriptors.
# With cap_keypoints, detect first, keep the strongest max_features keypoints, then describe only those. This holds
# detectors without an nfeatures setting (AKAZE) to the same keypoint budget as the others.
def detect_and_compute(
    img: np.ndarray,
    method: str = "SIFT",
    max_features: int = 3000,
    cap_keypoints: bool = False
):
    grayscale = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    detector, norm_type = create_detector(method, max_features)
    if not cap_keypoints:
        keypoints, descriptors = detector.detectAndCompute(grayscale, None)
        return keypoints, descriptors, norm_type

    keypoints = detector.detect(grayscale, None)
    strongest = sorted(keypoints, key=lambda keypoint: keypoint.response, reverse=True)[:max_features]
    keypoints, descriptors = detector.compute(grayscale, strongest)
    return keypoints, descriptors, norm_type

def match_descriptors(
    query_descriptors: np.ndarray,
    train_descriptors: np.ndarray,
    distance_norm: int,
    lowe_ratio: float = 0.75,
    use_flann: bool = False,
    flann_checks: int = 50
) -> Tuple[List[cv2.DMatch], List[cv2.DMatch]]:

    if not has_enough_descriptors(query_descriptors, train_descriptors):
        return [], []

    matcher = create_matcher(distance_norm, use_flann, flann_checks)
    candidate_pairs = matcher.knnMatch(query_descriptors, train_descriptors, k=2)
    return apply_ratio_test(candidate_pairs, lowe_ratio)


# Two-neighbor matching requires at least two descriptors in each image.
def has_enough_descriptors(query_descriptors: Optional[np.ndarray], train_descriptors: Optional[np.ndarray]) -> bool:
    return (
        query_descriptors is not None and train_descriptors is not None
        and len(query_descriptors) >= 2 and len(train_descriptors) >= 2
    )


# Use brute-force matching by default. With use_flann, float (L2) descriptors use a KD-tree index and binary
# descriptors use an LSH index. Both are approximate, and `flann_checks` trades accuracy for speed.
def create_matcher(distance_norm: int, use_flann: bool = False, flann_checks: int = 50) -> cv2.DescriptorMatcher:
    if not use_flann:
        return cv2.BFMatcher(distance_norm, crossCheck=False)

    if distance_norm == cv2.NORM_L2:
        index_params = {'algorithm': FLANN_INDEX_KDTREE, 'trees': 5}
    else:
        index_params = {'algorithm': FLANN_INDEX_LSH, 'table_number': 12, 'key_size': 20, 'multi_probe_level': 2}
    return cv2.FlannBasedMatcher(index_params, {'checks': flann_checks})


# Keep matches whose best candidate is sufficiently closer than the second-best.
# Return all best candidates and the subset that passes Lowe's ratio test.
def apply_ratio_test(
    candidate_pairs: Sequence[Sequence[cv2.DMatch]],
    lowe_ratio: float
) -> Tuple[List[cv2.DMatch], List[cv2.DMatch]]:
    best_matches = []
    confident_matches = []
    for candidates in candidate_pairs:
        if len(candidates) == 2:
            best, second_best = candidates
            best_matches.append(best)
            if best.distance < lowe_ratio * second_best.distance:
                confident_matches.append(best)
        elif len(candidates) == 1:
            # A single candidate cannot be evaluated by the ratio test.
            best_matches.append(candidates[0])

    return best_matches, confident_matches


def compute_reprojection_rmse(
    points_img1: np.ndarray,
    points_img2: np.ndarray,
    homography: Optional[np.ndarray],
    inlier_mask: Optional[np.ndarray]
) -> float:
    """
    Calculate the root mean square reprojection error in pixels over RANSAC inliers.
    Return infinity if no transform or inliers are available.

    points_img1[i] and points_img2[i] are the (x, y) positions of the i-th match in each image,
    and inlier_mask flags which of those matches RANSAC considered to fit the homography.
    """
    if homography is None or inlier_mask is None:
        return float("inf")

    is_inlier = inlier_mask.ravel().astype(bool)
    if not is_inlier.any():
        return float("inf")

    inliers_img1 = points_img1[is_inlier].reshape(-1, 1, 2).astype(np.float32)
    inliers_img2 = points_img2[is_inlier].reshape(-1, 2).astype(np.float32)

    predicted_img2 = cv2.perspectiveTransform(inliers_img1, homography).reshape(-1, 2)

    pixel_errors = np.linalg.norm(inliers_img2 - predicted_img2, axis=1)
    return float(np.sqrt(np.mean(pixel_errors ** 2)))


def estimate_homography(
    img1: np.ndarray,
    img2: np.ndarray,
    method: str = "SIFT",
    lowe_ratio: float = 0.75,
    ransac_threshold: float = 3.5,
    estimate_affine_only: bool = False,
    max_features: int = 3000,
    cap_keypoints: bool = False,
    use_flann: bool = False,
    flann_checks: int = 50,
    ransac_method: int = cv2.RANSAC
) -> MatchResult:
    """
    Detect and describe features, match descriptors, and use RANSAC to estimate
    a transform mapping points in img1 to img2.

    Set estimate_affine_only to estimate an affine transform instead of a homography.
    If estimation fails, H and inlier_mask are None, num_inliers is 0, and rmse is infinity.
    """
    start_time = time.perf_counter()

    keypoints1, descriptors1, distance_norm = detect_and_compute(img1, method, max_features, cap_keypoints)
    keypoints2, descriptors2, _ = detect_and_compute(img2, method, max_features, cap_keypoints)
    detected_time = time.perf_counter()
    best_matches, confident_matches = match_descriptors(
        descriptors1, descriptors2, distance_norm, lowe_ratio=lowe_ratio,
        use_flann=use_flann, flann_checks=flann_checks
    )
    matched_time = time.perf_counter()

    homography = None
    inlier_mask = None
    num_inliers = 0
    inlier_percentage = 0.0
    rmse = float("inf")

    if len(confident_matches) >= MIN_MATCHES_FOR_TRANSFORM:
        points_img1, points_img2 = get_matched_points(confident_matches, keypoints1, keypoints2)
        homography, inlier_mask = fit_transform_with_ransac(
            points_img1, points_img2, ransac_threshold, estimate_affine_only, ransac_method
        )

        if homography is not None and inlier_mask is not None:
            num_inliers = int(np.sum(inlier_mask))
            inlier_percentage = (num_inliers / len(confident_matches)) * 100.0
            rmse = compute_reprojection_rmse(points_img1, points_img2, homography, inlier_mask)

    end_time = time.perf_counter()
    elapsed_ms = (end_time - start_time) * 1000.0
    stage_times_ms = {
        "detect": (detected_time - start_time) * 1000.0,
        "match": (matched_time - detected_time) * 1000.0,
        "ransac": (end_time - matched_time) * 1000.0,
    }

    return MatchResult(
        detector_name=method.upper(),
        keypoints1=keypoints1,
        keypoints2=keypoints2,
        raw_matches=best_matches,
        good_matches=confident_matches,
        H=homography,
        inlier_mask=inlier_mask,
        num_inliers=num_inliers,
        inlier_ratio=inlier_percentage,
        rmse=rmse,
        exec_time_ms=elapsed_ms,
        stage_times_ms=stage_times_ms
    )


# Convert matched keypoints into corresponding pixel coordinates.
def get_matched_points(
    matches: List[cv2.DMatch],
    keypoints1: Tuple[cv2.KeyPoint, ...],
    keypoints2: Tuple[cv2.KeyPoint, ...]
) -> Tuple[np.ndarray, np.ndarray]:
    points_img1 = np.float32([keypoints1[match.queryIdx].pt for match in matches])
    points_img2 = np.float32([keypoints2[match.trainIdx].pt for match in matches])
    return points_img1, points_img2


# Estimate a homography or affine transform with RANSAC and return its inlier mask.
def fit_transform_with_ransac(
    points_img1: np.ndarray,
    points_img2: np.ndarray,
    ransac_threshold: float,
    affine_only: bool,
    method: int = cv2.RANSAC
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if not affine_only:
        return cv2.findHomography(points_img1, points_img2, method, ransac_threshold)

    affine_2x3, inlier_mask = cv2.estimateAffine2D(
        points_img1, points_img2, method=method, ransacReprojThreshold=ransac_threshold
    )
    if affine_2x3 is None:
        return None, inlier_mask

    return affine_to_homography(affine_2x3), inlier_mask
