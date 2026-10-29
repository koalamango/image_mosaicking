"""
Image and Video Input/Output
---
This module discovers supported image and video files, loads images, and
decodes sampled video frames for the mosaicking pipeline. It can resize large
images and frames, save extracted frames, and create a visual strip of selected
video keyframes.
"""

import glob
import os
from typing import Iterable, List, Optional

import cv2
import numpy as np

SUPPORTED_IMAGE_FILETYPES = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
SUPPORTED_VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".m4v")


# Check the data files exist and prepare the output folder
def verify_filesystem(data_root, out_root):
    os.makedirs(out_root, exist_ok=True)
    d1_path = os.path.join(data_root, "data_1")

    if len(find_image_files(d1_path)) < 2:
        print("[Setup] Real datasets not found in ./data — quitting")
        raise FileNotFoundError()


# List the files in the folder matching any of the glob patterns (no decoding), sorted by path.
# Matches both lower and upper case extensions, e.g. *.jpg and *.JPG.
def find_files(folder_path: str, glob_patterns: Iterable[str]) -> List[str]:
    if not os.path.isdir(folder_path):
        return []

    files = []
    for pattern in glob_patterns:
        files.extend(glob.glob(os.path.join(folder_path, pattern)))
        files.extend(glob.glob(os.path.join(folder_path, pattern.upper())))
    return sorted(set(files))


def find_image_files(folder_path: str) -> List[str]:
    return find_files(folder_path, SUPPORTED_IMAGE_FILETYPES)


# Find the video to use in a folder, or None if there isn't one. Formats are tried in the order of
# SUPPORTED_VIDEO_EXTENSIONS (so an .mp4 beats a .mov), and within a format the first file by name wins.
def find_video_file(folder_path: str) -> Optional[str]:
    for extension in SUPPORTED_VIDEO_EXTENSIONS:
        matches = find_files(folder_path, [f"*{extension}"])
        if matches:
            return matches[0]
    return None


# Load all image files found in the given folder, and downscale if too large to process
def load_images_from_folder(folder_path: str, max_width: int = 1600) -> List[np.ndarray]:
    files = find_image_files(folder_path)

    imgs = []
    for file in files:
        image = cv2.imread(file)
        if image is not None:
            if image.shape[1] > max_width:
                image = resize_image(image, max_width)
            imgs.append(image)
    return imgs


# Resize the image - keep the scale the same, reduce width.
def resize_image(image: np.ndarray, max_width: int) -> np.ndarray:
    scale = max_width / image.shape[1]
    return cv2.resize(image, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


# Load frames from the first video found in the folder
def load_video(
    folder: str,
    frame_step: int,
    max_frames: int,
    max_width: int,
    save_extracted_dir: Optional[str] = None
) -> List[np.ndarray]:
    video_file = find_video_file(folder)
    if video_file is None:
        print(f"Could not find a video file in the folder {folder}")
        raise FileNotFoundError()

    return extract_frames_from_video(
        video_file,
        frame_step=frame_step,
        max_frames=max_frames,
        max_width=max_width,
        save_extracted_dir=save_extracted_dir
    )


# extracts frames from a video file using cv2.VideoCapture.
def extract_frames_from_video(
    video_path: str,
    frame_step: int = 10,  # Sample every N-th raw video frame to avoid sampling extremely similar frames at high framerates
    max_frames: int = 60,  # Cap on total frames sampled to avoid crash on large videos
    max_width: int = 1280,  # Max width of extracted frames
    save_extracted_dir: Optional[str] = None
) -> List[np.ndarray]:

    frame_step = max(1, frame_step)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {video_path}")

    total_raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[Video Loader] Opened '{os.path.basename(video_path)}' "
          f"(Total frames: {total_raw_frames}, FPS: {fps:.1f})")

    # Automatically adapt frame_step if the video is very long so we cover the whole flight. Note, min frame_step must be 1.
    if total_raw_frames > 0 and (total_raw_frames // frame_step) > max_frames:
        frame_step = max(1, total_raw_frames // max(1, max_frames))
        print(f"[Video Loader] Adjusted frame_step to {frame_step} to span full video within {max_frames} samples.")

    if save_extracted_dir:
        os.makedirs(save_extracted_dir, exist_ok=True)

    try:
        return extract_frames(cap, frame_step, max_frames, max_width, save_extracted_dir)
    finally:
        cap.release()


# Simplistic function to read in frames. Steps through the video one frame at a time, and only decodes
# (via retrieve) the frames that should be sampled. grab() skips the expensive decode for the rest.
def extract_frames(
    cap: cv2.VideoCapture,
    frame_step: int,
    max_frames: int,
    max_width: int,
    save_extracted_dir: Optional[str]
) -> List[np.ndarray]:
    frames = []
    frame_idx = 0
    sampled_count = 0
    while True:
        if not cap.grab():
            break

        if frame_idx % frame_step == 0:
            ret, frame = cap.retrieve()
            if not ret:
                break
            if frame.shape[1] > max_width:
                frame = resize_image(frame, max_width)
            frames.append(frame)

            if save_extracted_dir:
                out_file = os.path.join(save_extracted_dir, f"frame_{frame_idx:05d}.png")
                cv2.imwrite(out_file, frame)

            sampled_count += 1
            if sampled_count >= max_frames:
                break

        frame_idx += 1

    return frames


def save_keyframe_strip_visual(keyframes: List[np.ndarray], out_path: str, thumb_height: int = 160):
    """Save a horizontal filmstrip of selected video keyframes for visuals."""
    thumbs = []
    for i, kf in enumerate(keyframes):
        scale = thumb_height / kf.shape[0]
        th = cv2.resize(kf, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.rectangle(th, (0, 0), (th.shape[1] - 1, th.shape[0] - 1), (237, 58, 124), 3)
        cv2.putText(th, f"KF #{i+1}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        thumbs.append(th)
    strip = np.hstack(thumbs)
    if not cv2.imwrite(out_path, strip):
        raise IOError(f"Could not write keyframe strip: {out_path}")
