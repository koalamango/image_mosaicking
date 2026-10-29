"""
Image and Video Mosaicking Pipeline
---
This module coordinates the full mosaicking workflow for still-image datasets and
video. It loads images or samples and selects video keyframes, estimates
transforms between frames, and assembles the aligned images into panoramas using
the warping and blending functions. Run it as a script to process the configured
datasets or specify input, output, and video frame-sampling options.
"""

import os
import argparse
from dataclasses import dataclass
import cv2
import numpy as np
from typing import List, Tuple, Optional

from features import estimate_homography
from media_io import load_images_from_folder, verify_filesystem, load_video, save_keyframe_strip_visual
from warping import (
    compute_canvas_bounds,
    warp_image_with_mask,
    apply_gain_compensation,
    blend_direct_overwrite,
    blend_distance_feather,
    blend_multiband_pyramid
)


DEFAULT_DETECTOR = "AKAZE"  # Feature detector used throughout the pipeline (SIFT, AKAZE or ORB)
MIN_INLIERS_FOR_RELIABLE_MATCH = 15  # Fewer matched feature points than this and the homography can't be trusted
MULTIBAND_PYRAMID_LEVELS = 4  # Number of frequency bands used by multiband blending
VIDEO_MAX_FRAMES = 60  # Cap on frames sampled from the video
VIDEO_MAX_WIDTH = 1280  # Sampled video frames are downscaled to at most this wide
VIDEO_KEYFRAME_MIN_DISPLACEMENT_RATIO = 0.10  # Smallest camera movement (as a fraction of the diagonal) for a new keyframe


# Filter down the sampled video keyframes to reduce the number of images we try and mosaic to just the key images we
# require - reducing the amount of computation required to generate a mosaic.
#
# Only selects a new keyframe when the image centre has translated sufficiently, preventing near duplicate frames from
# being included
def perform_optical_displacement_filter(
    imgs: List[np.ndarray],
    method: str = DEFAULT_DETECTOR,
    min_displacement_ratio: float = 0.25,
    max_displacement_ratio: float = 0.45,
    max_keyframes: int = 15
) -> List[np.ndarray]:

    if len(imgs) <= 3:
        return imgs

    frame_diagonal = np.hypot(imgs[0].shape[1], imgs[0].shape[0])
    min_shift = min_displacement_ratio * frame_diagonal
    max_shift = max_displacement_ratio * frame_diagonal

    keyframes = [imgs[0]]
    latest_keyframe = imgs[0]

    # The final frame is excluded here because it is always added below
    for candidate in imgs[1:-1]:
        shift = measure_shift_from_keyframe(candidate, latest_keyframe, method)
        if shift is not None and min_shift <= shift <= max_shift:
            keyframes.append(candidate)
            latest_keyframe = candidate

    # Always include the final frame if it wasn't just added
    if len(keyframes) == 1 or keyframes[-1] is not imgs[-1]:
        keyframes.append(imgs[-1])

    keyframes = limit_keyframe_count(keyframes, max_keyframes)

    print(f"[Keyframe Selector] Selected {len(keyframes)} geometric keyframes from {len(imgs)} video samples.")
    return keyframes


# How far (in pixels) has the camera moved between the keyframe and the candidate? None if they can't be reliably matched.
def measure_shift_from_keyframe(candidate: np.ndarray, keyframe: np.ndarray, method: str) -> Optional[float]:
    result = estimate_homography(candidate, keyframe, method=method)
    if result.H is None or result.num_inliers < MIN_INLIERS_FOR_RELIABLE_MATCH:
        return None

    # Track where the middle of the candidate lands in the keyframe: that is how far the camera moved
    height, width = candidate.shape[:2]
    candidate_centre = np.float32([[[width / 2.0, height / 2.0]]])
    centre_in_keyframe = cv2.perspectiveTransform(candidate_centre, result.H)
    return float(np.linalg.norm(centre_in_keyframe[0, 0] - candidate_centre[0, 0]))


# Cap total keyframes evenly if flight is very long
def limit_keyframe_count(keyframes: List[np.ndarray], max_keyframes: int) -> List[np.ndarray]:
    if len(keyframes) <= max_keyframes:
        return keyframes
    evenly_spaced_indices = np.linspace(0, len(keyframes) - 1, max_keyframes, dtype=int)
    return [keyframes[i] for i in evenly_spaced_indices]


# Compute transformation for each image to map it against the anchor image (either the last frame, or the middle)


def compute_homography_chain(
    imgs: List[np.ndarray],
    anchor_mode: str = "center",
    method: str = DEFAULT_DETECTOR,
    affine_regularization: bool = False
) -> Tuple[List[np.ndarray], int]:
    anchor_idx = choose_anchor_index(len(imgs), anchor_mode)

    homography_to_anchor_map: List[Optional[np.ndarray]] = [None] * len(imgs)
    homography_to_anchor_map[anchor_idx] = np.eye(3, dtype=np.float64)  # The anchor doesn't move

    # Images before the anchor link to the image after them: i -> i+1 -> ... -> anchor
    for frame_idx in range(anchor_idx - 1, -1, -1):
        link_frame_to_anchor_via_neighbour(
            imgs, homography_to_anchor_map, frame_idx, neighbour_idx=frame_idx + 1,
            method=method, affine_regularization=affine_regularization
        )

    # Images after the anchor link to the image before them: i -> i-1 -> ... -> anchor
    for frame_idx in range(anchor_idx + 1, len(imgs)):
        link_frame_to_anchor_via_neighbour(
            imgs, homography_to_anchor_map, frame_idx, neighbour_idx=frame_idx - 1,
            method=method, affine_regularization=affine_regularization
        )

    return homography_to_anchor_map, anchor_idx


# The anchor is the image every other image is aligned to: the middle one, or the last one
def choose_anchor_index(num_images: int, anchor_mode: str) -> int:
    return (num_images // 2) if anchor_mode == "center" else (num_images - 1)


# Work out how to map one image into the anchor's frame, using a neighbour whose mapping is already known
def link_frame_to_anchor_via_neighbour(
    imgs: List[np.ndarray],
    homography_to_anchor_map: List[Optional[np.ndarray]],
    frame_idx: int,
    neighbour_idx: int,
    method: str,
    affine_regularization: bool
) -> None:
    result = estimate_homography(
        imgs[frame_idx], imgs[neighbour_idx],
        method=method,
        estimate_affine_only=affine_regularization
    )
    if result.H is None:
        raise RuntimeError(f"Homography estimation failed between frame {frame_idx} and {neighbour_idx}")

    frame_to_neighbour = normalise_homography(result.H)
    neighbour_to_anchor = homography_to_anchor_map[neighbour_idx]
    homography_to_anchor_map[frame_idx] = normalise_homography(neighbour_to_anchor @ frame_to_neighbour)


# Scale a homography so its bottom-right entry is 1, which stops values drifting as matrices are multiplied
def normalise_homography(homography: np.ndarray) -> np.ndarray:
    return homography / homography[2, 2]


def mosaic_images(
    imgs: List[np.ndarray],
    method: str = DEFAULT_DETECTOR,
    anchor_mode: str = "center",
    blend_mode: str = "multiband",
    use_gain_compensation: bool = True,
    affine_regularization: bool = False
) -> np.ndarray:
    """
    Full end-to-end multi-image mosaicking pipeline.
      method options: 'SIFT', 'AKAZE', 'ORB'
      anchor_mode options: 'sequential', 'center'
      blend_mode options: 'overwrite', 'feather', 'multiband'
    """
    homography_to_anchor_map, anchor_idx = compute_homography_chain(
        imgs,
        anchor_mode=anchor_mode,
        method=method,
        affine_regularization=affine_regularization
    )

    shapes = [im.shape[:2] for im in imgs]
    canvas_offset, canvas_size = compute_canvas_bounds(shapes, homography_to_anchor_map)

    warped_imgs, warped_masks = warp_images(canvas_offset, canvas_size, homography_to_anchor_map, imgs)

    if use_gain_compensation:
        warped_imgs = apply_gain_compensation(warped_imgs, warped_masks, anchor_idx=anchor_idx)

    return apply_blend(warped_imgs, warped_masks, blend_mode)


def warp_images(
    canvas_offset: np.ndarray,
    canvas_size: Tuple[int, int],
    homography_to_anchor_map: List[np.ndarray],
    imgs: List[np.ndarray]
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Warps the images onto the shared canvas using the calculated mappings. Returns (warped_imgs, warped_masks)."""
    warped_imgs = []
    warped_masks = []
    for image, homography in zip(imgs, homography_to_anchor_map):
        warped_image, warped_mask = warp_image_with_mask(image, canvas_offset @ homography, canvas_size)
        warped_imgs.append(warped_image)
        warped_masks.append(warped_mask)
    return warped_imgs, warped_masks


def apply_blend(warped_imgs: List[np.ndarray], warped_masks: List[np.ndarray], blend_mode: str) -> np.ndarray:
    """Blend the warped images together to achieve a better join, using the chosen blend_mode."""
    if blend_mode == "overwrite":
        return blend_direct_overwrite(warped_imgs, warped_masks)
    elif blend_mode == "feather":
        return blend_distance_feather(warped_imgs, warped_masks)
    elif blend_mode == "multiband":
        return blend_multiband_pyramid(warped_imgs, warped_masks, num_levels=MULTIBAND_PYRAMID_LEVELS)
    else:
        raise ValueError(f"Unknown blend_mode: {blend_mode}")


@dataclass
class ImageDataset:
    folder: str  # Subfolder of the data root holding the images
    title: str  # Shown in the progress message
    num_images: int  # How many images are needed (and used) to build the mosaic
    output_file: str  # Name of the mosaic image written to the output folder


IMAGE_DATASETS = [
    ImageDataset("data_1", "Dataset 1 (2 Images: Drone Against Wall)", 2, "dataset1_final_panorama.png"),
    ImageDataset("data_2", "Dataset 2 (3 Images: Square)", 3, "dataset2_final_panorama.png"),
]


def run_all_experiments(
    data_root: str = "data",
    out_root: str = "outputs",
    video_frame_step: int = 10
):
    """
    Master runner that executes Datasets 1, 2, and 3 (including .mp4 video extraction)
    and populates outputs/ with every single image and chart required for Slides 4 through 13.
    """
    verify_filesystem(data_root, out_root)
    for dataset in IMAGE_DATASETS:
        process_image_dataset(dataset, data_root, out_root)
    process_video_dataset(data_root, out_root, video_frame_step)

    print(f"\nAll visuals and video keyframe outputs saved to: ./{out_root}/")


# Mosaic the first few images of a folder into a single panorama. Skipped if the folder has too few images.
def process_image_dataset(dataset: ImageDataset, data_root: str, out_root: str):
    imgs = load_images_from_folder(os.path.join(data_root, dataset.folder))
    if len(imgs) < dataset.num_images:
        return

    print(f">>> Processing {dataset.title}...")
    mosaic = mosaic_images(imgs[:dataset.num_images], method=DEFAULT_DETECTOR, blend_mode="multiband")
    cv2.imwrite(os.path.join(out_root, dataset.output_file), mosaic)


def process_video_dataset(data_root: str, out_root: str, video_frame_step: int):
    print(">>> Processing Dataset 3 (Drone Video / Sequence)...")

    imgs = load_video(
        os.path.join(data_root, "data_3"),
        frame_step=video_frame_step,
        max_frames=VIDEO_MAX_FRAMES,
        max_width=VIDEO_MAX_WIDTH,
        save_extracted_dir=os.path.join(out_root, "dataset3_extracted_frames")
    )
    if len(imgs) < 2:
        return

    keyframes = perform_optical_displacement_filter(
        imgs, method=DEFAULT_DETECTOR, min_displacement_ratio=VIDEO_KEYFRAME_MIN_DISPLACEMENT_RATIO
    )
    save_keyframe_strip_visual(keyframes, os.path.join(out_root, "dataset3_selected_keyframes_strip.png"))

    mosaic = mosaic_images(
        keyframes,
        method=DEFAULT_DETECTOR,
        anchor_mode="center",
        blend_mode="multiband",
        use_gain_compensation=True,
        affine_regularization=True
    )
    cv2.imwrite(os.path.join(out_root, "dataset3_final_aerial_mosaic.png"), mosaic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create image panoramas and a video-based aerial mosaic.")
    parser.add_argument("--data_dir", type=str, default="data", help="Root folder containing dataset subfolders")
    parser.add_argument("--frame_step", type=int, default=10, help="Sample every N-th frame from the .mp4 video")
    parser.add_argument("--out_dir", type=str, default="outputs", help="Output folder for slide visuals")
    args = parser.parse_args()
    run_all_experiments(args.data_dir, args.out_dir, args.frame_step)
