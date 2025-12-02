#!/usr/bin/env python3


import argparse
from pathlib import Path
import random
import math
import sys

from typing import Tuple, List

import numpy as np
from PIL import Image, ImageOps, ImageFilter, ImageStat, ImageChops, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True  # be resilient to partial files


# ---------------------------
# Heuristics / scoring utils
# ---------------------------

def shannon_entropy(gray_np: np.ndarray) -> float:
    """Shannon entropy (bits) of a grayscale uint8 image."""
    hist = np.bincount(gray_np.ravel(), minlength=256).astype(np.float64)
    p = hist / max(1.0, hist.sum())
    nz = p > 0
    return float(-(p[nz] * np.log2(p[nz])).sum())


def edge_density(gray_np: np.ndarray) -> float:
    """Simple edge density via Sobel magnitude."""
    # 3x3 Sobel kernels
    kx = np.array([[1, 0, -1],
                   [2, 0, -2],
                   [1, 0, -1]], dtype=np.float32)
    ky = np.array([[1,  2,  1],
                   [0,  0,  0],
                   [-1, -2, -1]], dtype=np.float32)

    # Convolve with 'valid' (simple and fast enough for small crops)
    gx = conv2d_valid(gray_np.astype(np.float32), kx)
    gy = conv2d_valid(gray_np.astype(np.float32), ky)
    mag = np.sqrt(gx * gx + gy * gy)

    # Normalize by an empirical factor to get a 0..1-ish density
    # We count pixels above a small threshold as "edges"
    thresh = max(10.0, mag.mean() + mag.std())
    edgypx = float((mag > thresh).sum())
    total = mag.size
    return edgypx / max(1.0, total)


def conv2d_valid(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Tiny valid conv (no padding)."""
    kh, kw = k.shape
    ih, iw = img.shape
    oh, ow = ih - kh + 1, iw - kw + 1
    if oh <= 0 or ow <= 0:
        return np.zeros((max(0, oh), max(0, ow)), dtype=np.float32)
    out = np.zeros((oh, ow), dtype=np.float32)
    for y in range(oh):
        ys = y
        ye = y + kh
        patch = img[ys:ye, 0:kw]
        acc = (patch * k).sum(axis=(0, 1))
        out[y, 0] = acc
        # slide horizontally
        for x in range(1, ow):
            patch = img[ys:ye, x:x+kw]
            out[y, x] = (patch * k).sum()
    return out


def brightness(gray_np: np.ndarray) -> float:
    """Mean brightness [0..255]."""
    return float(gray_np.mean())


# ---------------------------
# Crop candidate generator
# ---------------------------

def random_crop_coords(big_w: int, big_h: int, w: int, h: int) -> Tuple[int, int]:
    x = random.randint(0, big_w - w)
    y = random.randint(0, big_h - h)
    return x, y


def sample_candidates(img: Image.Image, crop_size: Tuple[int, int], n: int) -> List[Image.Image]:
    W, H = img.size
    w, h = crop_size
    out = []
    if W < w or H < h:
        return out
    for _ in range(n):
        x, y = random_crop_coords(W, H, w, h)
        out.append(img.crop((x, y, x + w, y + h)))
    return out


def postprocess(img: Image.Image,
                black_overlay_opacity: float = 0.9) -> Image.Image:
    """Apply a darkening overlay to the image."""

    if black_overlay_opacity > 0:
        overlay = Image.new("RGB", img.size, (0, 0, 0))
        img = Image.blend(img, overlay, black_overlay_opacity)

    return img

def accept_crop(
    crop: Image.Image,
    min_entropy: float,
    max_edge_density: float,
) -> bool:
    g = crop.convert("L")
    g_np = np.asarray(g, dtype=np.uint8)

    ent = shannon_entropy(g_np)
    ed = edge_density(g_np)
    br = brightness(g_np)

    if ent < min_entropy:
        return False
    if ed > max_edge_density:
        return False
    return True


def process_folder(
    src: Path,
    out: Path,
    target_w: int,
    target_h: int,
    num_outputs: int,
    min_entropy: float,
    max_edge_density: float,
    candidates_per_image: int
):

    out.mkdir(parents=True, exist_ok=True)

    # Collect sources
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = random.shuffle([p for p in src.iterdir() if p.suffix.lower() in exts])

    saved = 0
    attempts = 0
    max_attempts = num_outputs * 50  # generous upper bound

    print(f"Found {len(files)} screenshot(s). Target: {num_outputs} backgrounds of {target_w}x{target_h}px.")
    if not files:
        print("No input images found. Exiting.")
        return

    for img_path in files:
        if saved >= num_outputs:
            break
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Could not open {img_path.name}: {e}")
            continue

        # Candidate crops
        crops = sample_candidates(img, (target_w, target_h), candidates_per_image)

        for i, crop in enumerate(crops):
            attempts += 1
            if accept_crop(
                crop=crop,
                min_entropy=min_entropy,
                max_edge_density=max_edge_density
            ):
                out_img = postprocess(crop)
                out_name = f"{img_path.stem}_{i:02d}_{saved:04d}.jpg"
                out_img.save(out / out_name)
                saved += 1
                if saved % 5 == 0:
                    print(f"Saved {saved}/{num_outputs} ...")
                if saved >= num_outputs:
                    break

            if attempts >= max_attempts:
                break

        if attempts >= max_attempts or saved >= num_outputs:
            break

    print(f"Saved {saved} background(s) to: {out.resolve()}")



def parse_args():
    ap = argparse.ArgumentParser(description="Create OCR-friendly background textures from D2R screenshots.")
    ap.add_argument("--src", required=True, help="Folder with in-game screenshots (jpg/png).")
    ap.add_argument("--out", required=True, help="Output folder for textures.")
    ap.add_argument("--num", type=int, default=20, help="How many textures to output.")
    ap.add_argument("--width", type=int, default=512, help="Output crop width.")
    ap.add_argument("--height", type=int, default=128, help="Output crop height.")
    ap.add_argument("--min-entropy", type=float, default=3.5,
                    help="Reject crops with less texture than this (bits). Lower if too strict.")
    ap.add_argument("--max-edge-density", type=float, default=0.08,
                    help="Reject crops with too many sharp edges (likely text/characters). Raise if too strict.")
    ap.add_argument("--candidates-per-image", type=int, default=40,
                    help="How many random crops to try per screenshot.")
    args = ap.parse_args()

    # booleans
    def to_bool(s: str) -> bool:
        return str(s).lower() in ("1", "true", "t", "yes", "y")
    return args


def main():
    args = parse_args()
    src = Path(args.src)
    out = Path(args.out)
    if not src.exists() or not src.is_dir():
        print(f"Source folder not found: {src}")
        sys.exit(1)

    process_folder(
        src=src,
        out=out,
        target_w=args.width,
        target_h=args.height,
        num_outputs=args.num,
        min_entropy=args.min_entropy,
        max_edge_density=args.max_edge_density,
        candidates_per_image=args.candidates_per_image
    )


if __name__ == "__main__":
    main()
