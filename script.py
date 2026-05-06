#!/usr/bin/env python3
"""
video_to_image.py — Turn a video into 3 types of single images.

Usage:
    python video_to_image.py <video_file> [--max-frames 300]

Outputs (saved next to your script or in current dir):
    <name>_long_exposure.jpg   — All frames averaged (motion blur / long exposure)
    <name>_barcode.jpg         — One color column per frame (movie barcode)
    <name>_median_ghost.jpg    — Static background sharp, movement ghosted/blurred
"""

import cv2
import numpy as np
import sys
import os
import argparse


def load_frames(video_path: str, max_frames: int = 300):
    """Read up to max_frames evenly sampled frames from the video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = max_frames  # fallback for some containers

    step = max(1, total // max_frames)
    frames = []
    frame_idx = 0

    print(f"  Video: {total} total frames, sampling every {step} frames (up to {max_frames})")

    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        frame_idx += step
        if len(frames) >= max_frames:
            break

    cap.release()
    print(f"  Loaded {len(frames)} frames  ({frames[0].shape[1]}x{frames[0].shape[0]} px)")
    return frames


def long_exposure(frames):
    """Average all frames — moving things blur/ghost, still things stay sharp."""
    print("  Computing long exposure (mean blend)…")
    acc = np.zeros_like(frames[0], dtype=np.float64)
    for f in frames:
        acc += f.astype(np.float64)
    result = (acc / len(frames)).astype(np.uint8)
    return result


def movie_barcode(frames, output_width: int = 1920, output_height: int = 400):
    """
    Compress each frame to a single average-color column, then tile them
    side by side — the classic 'movie barcode' look.
    """
    print("  Computing movie barcode…")
    columns = []
    for f in frames:
        # Average all pixels in the frame → one color
        avg_color = f.mean(axis=(0, 1))  # shape (3,)
        col = np.full((output_height, 1, 3), avg_color, dtype=np.uint8)
        columns.append(col)

    barcode = np.concatenate(columns, axis=1)  # (H, N, 3)
    # Resize to desired output width
    barcode = cv2.resize(barcode, (output_width, output_height), interpolation=cv2.INTER_LINEAR)
    return barcode


def median_ghost(frames):
    """
    Median blend: static areas come out sharp and clear,
    areas with movement become a ghostly smear of all their positions.
    Works best with 20–60 frames; for large videos we subsample.
    """
    print("  Computing median ghost blend…")
    # Median on many large frames can be memory-heavy; subsample to ≤60
    if len(frames) > 60:
        idx = np.linspace(0, len(frames) - 1, 60, dtype=int)
        sample = [frames[i] for i in idx]
    else:
        sample = frames

    stack = np.stack(sample, axis=0).astype(np.float32)  # (N, H, W, 3)
    result = np.median(stack, axis=0).astype(np.uint8)
    return result


def save(img, path):
    cv2.imwrite(path, img)
    size_kb = os.path.getsize(path) // 1024
    print(f"  Saved → {path}  ({size_kb} KB)")


def main():
    parser = argparse.ArgumentParser(description="Video → single-image effects")
    parser.add_argument("video", help="Path to input video file")
    parser.add_argument("--max-frames", type=int, default=300,
                        help="Max frames to sample (default 300; more = slower but smoother)")
    args = parser.parse_args()

    if not os.path.exists(args.video):
        print(f"Error: file not found — {args.video}")
        sys.exit(1)

    base = os.path.splitext(os.path.basename(args.video))[0]
    out_dir = os.path.dirname(os.path.abspath(args.video))

    print(f"\n=== Loading frames from '{args.video}' ===")
    frames = load_frames(args.video, max_frames=args.max_frames)

    print("\n=== 1/3  Long Exposure ===")
    img = long_exposure(frames)
    save(img, os.path.join(out_dir, f"{base}_long_exposure.jpg"))

    print("\n=== 2/3  Movie Barcode ===")
    img = movie_barcode(frames)
    save(img, os.path.join(out_dir, f"{base}_barcode.jpg"))

    print("\n=== 3/3  Median Ghost ===")
    img = median_ghost(frames)
    save(img, os.path.join(out_dir, f"{base}_median_ghost.jpg"))

    print("\n✅  Done! All 3 images saved.")


if __name__ == "__main__":
    main()