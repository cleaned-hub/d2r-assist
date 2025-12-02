"""
generate_ocr_dataset.py
-----------------------
Generate a synthetic OCR dataset from a custom font + word list.
Now with:
  - N random sizes per word (default 5 via --per-word)
  - Random background textures (folder) or procedural textures (fallback)
  - Pillow >=10 compatible (textbbox) with fallback to textsize
  - Variable-sized canvases sized to the text with padding

Usage:
  python generate_ocr_dataset.py --font fonts/Exocet.ttf --words words.txt --out dataset \
    --per-word 5 --textures ./textures --min-font 22 --max-font 56
"""

import os
import json
import random
import argparse
from pathlib import Path
from typing import List, Tuple, Optional

from PIL import (
    Image, ImageDraw, ImageFont, ImageFilter, ImageOps, ImageChops
)

# -----------------------------
# Utility
# -----------------------------

def safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def read_words(words_path: Path) -> List[str]:
    with open(words_path, "r", encoding="utf-8") as f:
        return [w.strip() for w in f if w.strip()]

def build_charset(words: List[str]) -> List[str]:
    return sorted(set("".join(words)))

def save_charset(charset: List[str], out_dir: Path) -> None:
    (out_dir / "charset.txt").write_text("\n".join(charset), encoding="utf-8")
    (out_dir / "charset.json").write_text(
        json.dumps({"characters": charset}, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

def list_textures(textures_dir: Optional[Path]) -> List[Path]:
    if not textures_dir or not textures_dir.exists():
        return []
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    return [p for p in textures_dir.iterdir() if p.suffix.lower() in exts]

# -----------------------------
# Background generation
# -----------------------------

def random_solid_color_bg(size: Tuple[int, int]) -> Image.Image:
    # dark-ish solid to simulate game UI backgrounds
    base = random.randint(0, 30)
    color = (base, base, base)
    return Image.new("RGB", size, color)

def random_linear_gradient_bg(size: Tuple[int, int]) -> Image.Image:
    w, h = size
    start = random.randint(0, 20)
    end = start + random.randint(20, 80)
    top = (start, start, start)
    bottom = (end, end, end)
    grad = Image.new("RGB", (1, h))
    for y in range(h):
        t = y / max(1, h - 1)
        r = int(top[0] * (1 - t) + bottom[0] * t)
        g = int(top[1] * (1 - t) + bottom[1] * t)
        b = int(top[2] * (1 - t) + bottom[2] * t)
        grad.putpixel((0, y), (r, g, b))
    grad = grad.resize((w, h), Image.BILINEAR)
    return grad

def random_noise_overlay(size: Tuple[int, int], alpha: float = 0.25) -> Image.Image:
    # grayscale noise then convert to RGB and blend
    w, h = size
    noise = Image.effect_noise((w, h), random.uniform(20, 60)).convert("RGB")
    return noise.point(lambda p: int(p * (0.4 + random.random() * 0.4)))

def texture_bg_from_file(tex_path: Path, size: Tuple[int, int]) -> Image.Image:
    img = Image.open(tex_path).convert("RGB")
    # random crop/resize to fit
    W, H = img.size
    w, h = size
    if W < w or H < h:
        img = img.resize((max(w, W), max(h, H)), Image.BICUBIC)
        W, H = img.size
    # random crop
    x = random.randint(0, max(0, W - w))
    y = random.randint(0, max(0, H - h))
    img = img.crop((x, y, x + w, y + h))
    # subtle blur/sharpen jitter
    if random.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 0.8)))
    return img

def make_background(size: Tuple[int, int], textures: List[Path]) -> Image.Image:
    use_tex = textures and random.random() < 1
    if use_tex:
        bg = texture_bg_from_file(random.choice(textures), size)
    else:
        # Procedural mix
        if random.random() < 0.5:
            bg = random_linear_gradient_bg(size)
        else:
            bg = random_solid_color_bg(size)
        if random.random() < 0.8:
            n = random_noise_overlay(size)
            bg = ImageChops.add_modulo(bg, n)
    # final mild contrast tweak
    if random.random() < 0.5:
        bg = ImageOps.autocontrast(bg, cutoff=random.randint(0, 5))
    return bg

# -----------------------------
# Text rendering & augmentation
# -----------------------------

def measure_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> Tuple[int, int]:
    # Pillow >= 10 uses textbbox; fallback to textsize for older versions
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    except AttributeError:
        w, h = draw.textsize(text, font=font)
    return w, h

def render_text_layer(text: str, font: ImageFont.FreeTypeFont, pad: int = 8) -> Image.Image:
    # First measure text on a temp canvas
    tmp = Image.new("L", (4, 4), 0)
    d = ImageDraw.Draw(tmp)
    w, h = measure_text(d, text, font)
    # build a tight canvas with padding
    W, H = w + pad * 2, h + pad * 2
    layer = Image.new("L", (W, H), 0)
    d2 = ImageDraw.Draw(layer)

    # Centered
    x = (W - w) // 2
    y = (H - h) // 2

    # Optional stroke for legibility (thin)
    # stroke_w = 1 if random.random() < 0.7 else 0
    # d2.text((x, y), text, fill=255, font=font,
    #         stroke_width=stroke_w, stroke_fill=0 if stroke_w else None)

    # Mild blur (antialiasing-ish) occasionally
    # if random.random() < 0.25:
    #     layer = layer.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 0.9)))

    return layer

def composite_on_bg(text_layer: Image.Image, bg: Image.Image) -> Image.Image:
    # Center the text layer onto the bg
    bw, bh = bg.size
    tw, th = text_layer.size
    # If text layer is larger than bg (rare), pad bg
    if tw > bw or th > bh:
        pad_w = max(0, tw - bw) + 8
        pad_h = max(0, th - bh) + 8
        bg = ImageOps.expand(bg, border=(pad_w//2, pad_h//2, pad_w - pad_w//2, pad_h - pad_h//2), fill=0)
        bw, bh = bg.size

    x = (bw - tw) // 2
    y = (bh - th) // 2
    # Convert text layer to alpha mask; paint light text color on bg
    alpha = text_layer
    # Text color: near-white (simulate glow/bright UI text)
    tc = random.randint(220, 255)
    text_rgb = Image.new("RGB", text_layer.size, (tc, tc, tc))
    bg.paste(text_rgb, (x, y), mask=alpha)
    return bg

# -----------------------------
# Main dataset generation
# -----------------------------

def generate_images_for_word(
    word: str,
    font_path: Path,
    per_word: int,
    textures: List[Path],
    min_font: int,
    max_font: int,
    max_canvas_w: int,
    max_canvas_h: int
) -> List[Image.Image]:
    imgs = []
    for _ in range(50):
        # Choose a size but keep orientation PERFECTLY horizontal
        font_size = random.randint(min_font, max_font)
        font = ImageFont.truetype(str(font_path), size=font_size)

        # Render text to its own layer (no rotation, no shear)
        text_layer = render_text_layer(word, font, pad=8)

        # Create background sized to fit text layer + margin (clamped by max canvas)
        tw, th = text_layer.size
        margin = random.randint(8, 18)
        W = min(max_canvas_w, tw + margin * 2)
        H = min(max_canvas_h, th + margin * 2)

        bg = make_background((W, H), textures)

        # Composite (centered). Still horizontal.
        img = composite_on_bg(text_layer, bg)

        # Mild, non-geometric post-processing only (no transform)
        if random.random() < 0.25:
            img = img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=120, threshold=2))
        if random.random() < 0.15:
            img = ImageOps.autocontrast(img, cutoff=random.randint(0, 3))

        imgs.append(img.convert("L"))  # grayscale final
    return imgs


def generate_dataset(
    font_path: Path,
    words_path: Path,
    output_dir: Path,
    per_word: int = 20,
    textures_dir: Optional[Path] = None,
    min_font: int = 12,
    max_font: int = 24,
    max_canvas_w: int = 512,
    max_canvas_h: int = 128
) -> None:
    safe_mkdir(output_dir)
    out_images = output_dir / "images"
    safe_mkdir(out_images)

    words = read_words(words_path)
    if not words:
        raise ValueError("Word list is empty.")

    # Charset
    charset = build_charset(words)
    save_charset(charset, output_dir)

    # Textures
    textures = list_textures(textures_dir)

    # Generate
    idx = 1
    labels_path = output_dir / "labels.txt"
    with open(labels_path, "w", encoding="utf-8") as lf:
        for word in words:
            imgs = generate_images_for_word(
                word=word,
                font_path=font_path,
                per_word=per_word,
                textures=textures,
                min_font=min_font,
                max_font=max_font,
                max_canvas_w=max_canvas_w,
                max_canvas_h=max_canvas_h
            )
            for im in imgs:
                name = f"{idx:06d}.png"
                im.save(out_images / name)
                lf.write(f"{name}\t{word}\n")
                idx += 1

    print(f"✅ Dataset created at: {output_dir}")
    print(f"   Total images: {idx - 1}")
    print(f"   Unique words: {len(words)}")
    print(f"   Charset size: {len(charset)}")
    if textures:
        print(f"   Textures used from: {textures_dir} ({len(textures)} files)")
    else:
        print("   Used procedural backgrounds (no texture folder provided).")

# -----------------------------
# CLI
# -----------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", required=True, help="Path to .ttf/.otf font file")
    ap.add_argument("--words", required=True, help="Path to word list (one phrase per line)")
    ap.add_argument("--out", default="dataset", help="Output folder")
    ap.add_argument("--per-word", type=int, default=5, help="Images to generate per word")
    ap.add_argument("--textures", default=None, help="Folder with background textures (optional)")

    ap.add_argument("--min-font", type=int, default=22, help="Min font size")
    ap.add_argument("--max-font", type=int, default=56, help="Max font size")
    ap.add_argument("--max-canvas-w", type=int, default=512, help="Max canvas width")
    ap.add_argument("--max-canvas-h", type=int, default=128, help="Max canvas height")
    args = ap.parse_args()

    generate_dataset(
        font_path=Path(args.font),
        words_path=Path(args.words),
        output_dir=Path(args.out),
        per_word=args.per_word,
        textures_dir=Path(args.textures) if args.textures else None,
        min_font=args.min_font,
        max_font=args.max_font,
        max_canvas_w=args.max_canvas_w,
        max_canvas_h=args.max_canvas_h
    )
