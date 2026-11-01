"""
Image Warping, Exposure Compensation, and Blending
---
This module maps aligned images onto a shared canvas, builds masks to identify
valid image regions, and compensates for brightness differences in overlapping
areas. It combines the warped images using direct overwrite, distance-based
feathering, or multiband blending to produce a seamless composite.
"""

from collections import deque
import cv2
import numpy as np
from typing import List, Tuple

MAX_CANVAS_DIM = 12000  # Beyond this many pixels per side the homographies have almost certainly blown up
MASK_EROSION_KERNEL = np.ones((3, 3), np.uint8)  # Erosion removes 1px black anti-aliased edge artifacts
MIN_OVERLAP_PIXELS = 500  # Two images must share at least this many pixels to compare their brightness
GAIN_LIMITS = (0.7, 1.4)  # Per-channel brightness adjustment is clamped to this range to prevent extreme colour shifts
FEATHER_EXPONENT = 1.5  # Raises the edge distance to this power for a smoother roll-off
DIVISION_EPSILON = 1e-5  # Stops divide-by-zero when an image is completely black


# Promote a 2x3 affine matrix to the equivalent 3x3 homography
def affine_to_homography(affine: np.ndarray) -> np.ndarray:
    return np.vstack([affine, [0.0, 0.0, 1.0]])


# How far (in pixels) does the centre of an image of this (height, width) move under the transform?
def centre_shift(transform: np.ndarray, image_shape: Tuple[int, int]) -> float:
    height, width = image_shape
    centre = np.float32([[[width / 2.0, height / 2.0]]])
    moved_centre = cv2.perspectiveTransform(centre, transform)
    return float(np.linalg.norm(moved_centre[0, 0] - centre[0, 0]))


# Work out how big the canvas needs to be to hold every warped image, and how far to shift
# everything so that nothing lands at a negative coordinate.
def compute_canvas_bounds(
    image_shapes: List[Tuple[int, int]],
    homographies_to_anchor: List[np.ndarray],
    max_canvas_dim: int = MAX_CANVAS_DIM
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Given a list of image (height, width) shapes and their 3x3 Homography matrices mapping
    into a common anchor frame, project all 4 corners of every image to compute:
      - canvas_offset: 3x3 Translation matrix shifting negative coordinates to (0, 0).
      - (canvas_width, canvas_height): Total bounding box dimensions.
    Raises RuntimeError if projective blow-up exceeds max_canvas_dim.
    """
    corners_in_anchor_frame = np.vstack([
        project_image_corners(image_shape, homography)
        for image_shape, homography in zip(image_shapes, homographies_to_anchor)
    ])

    x_min, y_min = np.floor(np.min(corners_in_anchor_frame, axis=0)).astype(int)
    x_max, y_max = np.ceil(np.max(corners_in_anchor_frame, axis=0)).astype(int)

    canvas_width = int(x_max - x_min)
    canvas_height = int(y_max - y_min)

    if not (0 < canvas_width <= max_canvas_dim and 0 < canvas_height <= max_canvas_dim):
        raise RuntimeError(
            f"Canvas dimension explosion detected ({canvas_width}x{canvas_height} px). "
            f"Enable keyframe sub-sampling or affine regularization for long sequences."
        )

    # Shifting by (-x_min, -y_min) puts the top-left corner of the bounding box at (0, 0)
    canvas_offset = np.array([
        [1.0, 0.0, -float(x_min)],
        [0.0, 1.0, -float(y_min)],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    return canvas_offset, (canvas_width, canvas_height)


# Where do the four corners of an image end up after the homography? Returns four (x, y) points.
def project_image_corners(image_shape: Tuple[int, int], homography: np.ndarray) -> np.ndarray:
    height, width = image_shape
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]]).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(corners, homography).reshape(-1, 2)


# Place an image onto the canvas, and also produce a mask saying which canvas pixels the image actually covers.
def warp_image_with_mask(
    img: np.ndarray,
    image_to_canvas: np.ndarray,
    canvas_size: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Inverse-warp an image onto canvas_size using the combined matrix image_to_canvas = canvas_offset @ homography
    with bilinear interpolation. Also generates an eroded binary validity mask
    to prevent dark border interpolation fringes.
    """
    warped_img = cv2.warpPerspective(
        img, image_to_canvas, canvas_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    # Warp a solid white rectangle the same size as the image: wherever it lands is "valid" canvas
    source_mask = np.full(img.shape[:2], 255, dtype=np.uint8)
    warped_mask = cv2.warpPerspective(
        source_mask, image_to_canvas, canvas_size,
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )
    warped_mask = cv2.erode(warped_mask, MASK_EROSION_KERNEL, iterations=1)
    return warped_img, warped_mask


# Make the brightness of all images consistent, starting from the anchor and working outwards through overlaps.
def apply_gain_compensation(
    warped_imgs: List[np.ndarray],
    warped_masks: List[np.ndarray],
    anchor_idx: int = 0
) -> List[np.ndarray]:
    """
    Normalize exposure differences across overlapping regions relative to anchor_idx
    by matching mean luminance inside pairwise overlap masks.

    Starting at the anchor, each image that overlaps an already-corrected image is scaled (per colour channel)
    so its average brightness in the overlap matches. Images with no chain of overlaps back to the anchor
    are left unchanged.
    """
    adjusted_imgs = [img.astype(np.float32) for img in warped_imgs]
    corrected = {anchor_idx}
    to_visit = deque([anchor_idx])

    while to_visit:
        reference_idx = to_visit.popleft()
        for other_idx in range(len(adjusted_imgs)):
            if other_idx in corrected:
                continue

            overlap = (warped_masks[reference_idx] > 0) & (warped_masks[other_idx] > 0)
            if np.sum(overlap) > MIN_OVERLAP_PIXELS:
                gain = compute_gain_to_match(adjusted_imgs[reference_idx], adjusted_imgs[other_idx], overlap)
                adjusted_imgs[other_idx] = np.clip(adjusted_imgs[other_idx] * gain, 0, 255)
                corrected.add(other_idx)
                to_visit.append(other_idx)

    return [np.uint8(img) for img in adjusted_imgs]


# The per-channel multiplier that makes `img` as bright as `reference_img` inside the overlap region
def compute_gain_to_match(reference_img: np.ndarray, img: np.ndarray, overlap: np.ndarray) -> np.ndarray:
    reference_brightness = np.mean(reference_img[overlap], axis=0)
    brightness = np.mean(img[overlap], axis=0)
    gain = (reference_brightness + DIVISION_EPSILON) / (brightness + DIVISION_EPSILON)
    return np.clip(gain, *GAIN_LIMITS)


def blend_direct_overwrite(
    warped_imgs: List[np.ndarray],
    warped_masks: List[np.ndarray]
) -> np.ndarray:
    """Baseline Method 1: Naive direct pixel overwrite (leaves visible exposure seams)."""
    canvas = np.zeros_like(warped_imgs[0], dtype=np.uint8)
    for img, mask in zip(warped_imgs, warped_masks):
        is_valid = mask > 0
        canvas[is_valid] = img[is_valid]
    return canvas


def blend_distance_feather(
    warped_imgs: List[np.ndarray],
    warped_masks: List[np.ndarray]
) -> np.ndarray:
    """
    Method 2: Euclidean Distance-Transform Alpha Feathering.
    Weights each pixel by its distance to the nearest image boundary:
    I_out(x) = sum(w_i(x) * I_i(x)) / sum(w_i(x))
    """
    weighted_pixel_sum = np.zeros(warped_imgs[0].shape, dtype=np.float32)
    weight_sum = np.zeros(warped_imgs[0].shape[:2], dtype=np.float32)

    for img, mask in zip(warped_imgs, warped_masks):
        # Pixels near the middle of an image count for more than pixels near its edge
        edge_distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        weight = np.power(edge_distance, FEATHER_EXPONENT)
        weighted_pixel_sum += img.astype(np.float32) * weight[..., None]
        weight_sum += weight

    is_covered = weight_sum > 1e-6
    blended = np.zeros_like(warped_imgs[0], dtype=np.uint8)
    blended[is_covered] = np.clip(weighted_pixel_sum[is_covered] / weight_sum[is_covered, None], 0, 255).astype(np.uint8)
    return blended


def blend_multiband_pyramid(
    warped_imgs: List[np.ndarray],
    warped_masks: List[np.ndarray],
    num_levels: int = 4,
    hard_masks: bool = False
) -> np.ndarray:
    """
    Method 3: Multi-Band Laplacian Pyramid Blending with Voronoi / Distance Partition Masks.
    Blends low-frequency sky gradients smoothly across wide zones while keeping
    high-frequency architectural edges crisp and ghost-free.

    Each image is split into frequency bands (a Laplacian pyramid). Every band is blended using
    a weight map that is blurred by the same amount as that band, so fine detail changes
    over a short distance and smooth gradients change over a long one. The bands are then added
    back together to rebuild the final picture.
    """
    original_height, original_width = warped_imgs[0].shape[:2]
    padded_imgs, padded_masks = pad_for_pyramid(warped_imgs, warped_masks, num_levels)
    weight_maps = compute_partition_weights(padded_masks, hard_masks=hard_masks)

    # Sum, across all images, of (each image's frequency bands x its weight at that band's resolution)
    blended_pyramid = None
    for img, weight_map in zip(padded_imgs, weight_maps):
        laplacian_pyramid = build_laplacian_pyramid(img, num_levels)
        weight_pyramid = build_gaussian_pyramid(weight_map, num_levels)
        weighted_bands = [band * weight[..., None] for band, weight in zip(laplacian_pyramid, weight_pyramid)]

        if blended_pyramid is None:
            blended_pyramid = weighted_bands
        else:
            for level, weighted_band in enumerate(weighted_bands):
                blended_pyramid[level] += weighted_band

    blended = collapse_laplacian_pyramid(blended_pyramid)

    blended = blended[:original_height, :original_width]  # Remove the padding
    covered_by_any_image = np.any(np.stack([mask > 0 for mask in warped_masks], axis=0), axis=0)
    blended[~covered_by_any_image] = 0
    return np.clip(blended, 0, 255).astype(np.uint8)


# Each pyramid level halves the size, so pad the bottom/right until the size divides evenly by 2^num_levels
def pad_for_pyramid(
    warped_imgs: List[np.ndarray],
    warped_masks: List[np.ndarray],
    num_levels: int
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    height, width = warped_imgs[0].shape[:2]
    size_multiple = 2 ** num_levels
    pad_bottom = (size_multiple - (height % size_multiple)) % size_multiple
    pad_right = (size_multiple - (width % size_multiple)) % size_multiple

    padded_imgs = [
        cv2.copyMakeBorder(img, 0, pad_bottom, 0, pad_right, cv2.BORDER_REFLECT).astype(np.float32)
        for img in warped_imgs
    ]
    padded_masks = [
        cv2.copyMakeBorder(mask, 0, pad_bottom, 0, pad_right, cv2.BORDER_CONSTANT, value=0)
        for mask in warped_masks
    ]
    return padded_imgs, padded_masks


# One weight map per image, valued by distance from that image's edge, scaled so the weights sum to 1.0
# at every pixel covered by at least one image.
#
# With hard_masks every pixel instead belongs entirely to the image whose edge is furthest away there (a Voronoi-style
# partition), so each frequency band only mixes images across the blur of its own pyramid level. The default (soft)
# weights average the images across the whole overlap, which behaves like feathering in the fine bands.
def compute_partition_weights(masks: List[np.ndarray], hard_masks: bool = False) -> List[np.ndarray]:
    edge_distances = []
    for mask in masks:
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5).astype(np.float32)
        edge_distances.append(distance + 1e-6 * (mask > 0).astype(np.float32))  # Tiny bias so edge pixels still count

    distance_stack = np.stack(edge_distances, axis=0)
    total_distance = np.sum(distance_stack, axis=0)
    is_covered = total_distance > 0

    if hard_masks:
        owner = np.argmax(distance_stack, axis=0)
        return [((owner == idx) & is_covered).astype(np.float32) for idx in range(len(masks))]

    weight_maps = []
    for distance in edge_distances:
        weights = np.zeros_like(distance, dtype=np.float32)
        weights[is_covered] = distance[is_covered] / total_distance[is_covered]
        weight_maps.append(weights)
    return weight_maps


# Repeatedly blur and halve the image. Index 0 is full size, index num_levels is the smallest.
def build_gaussian_pyramid(img: np.ndarray, num_levels: int) -> List[np.ndarray]:
    pyramid = [img]
    for _ in range(num_levels):
        pyramid.append(cv2.pyrDown(pyramid[-1]))
    return pyramid


# Each level holds only the detail lost between one Gaussian level and the next, with the smallest
# (blurriest) Gaussian level kept at the end. Index 0 is full size.
def build_laplacian_pyramid(img: np.ndarray, num_levels: int) -> List[np.ndarray]:
    gaussian_pyramid = build_gaussian_pyramid(img, num_levels)
    laplacian_pyramid = []
    for level in range(num_levels):
        finer, coarser = gaussian_pyramid[level], gaussian_pyramid[level + 1]
        coarser_enlarged = cv2.pyrUp(coarser, dstsize=(finer.shape[1], finer.shape[0]))
        laplacian_pyramid.append(finer - coarser_enlarged)
    laplacian_pyramid.append(gaussian_pyramid[num_levels])
    return laplacian_pyramid


# Rebuild the picture: start from the smallest level, enlarge it, and add the detail from the next level up, repeat.
def collapse_laplacian_pyramid(laplacian_pyramid: List[np.ndarray]) -> np.ndarray:
    num_levels = len(laplacian_pyramid) - 1
    img = laplacian_pyramid[num_levels]
    for level in range(num_levels - 1, -1, -1):
        finer_band = laplacian_pyramid[level]
        img = cv2.pyrUp(img, dstsize=(finer_band.shape[1], finer_band.shape[0])) + finer_band
    return img
