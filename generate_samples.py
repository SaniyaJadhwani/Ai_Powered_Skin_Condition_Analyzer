"""
generate_samples.py
--------------------
Creates synthetic sample test images for each skin disease class.
These are colored gradient images with class labels — purely for testing
the Streamlit upload flow without needing real medical images.

Run:
    python generate_samples.py
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUTPUT_DIR = "sample_images"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASSES = {
    "acne_sample": {
        "bg_color": (180, 100, 100),
        "accent":   (220, 60,  60),
        "label":    "ACNE",
        "subtitle": "Red inflamed pimples / papules",
    },
    "eczema_sample": {
        "bg_color": (190, 130, 80),
        "accent":   (220, 100, 50),
        "label":    "ECZEMA",
        "subtitle": "Dry, red, itchy patches",
    },
    "psoriasis_sample": {
        "bg_color": (190, 160, 80),
        "accent":   (210, 180, 50),
        "label":    "PSORIASIS",
        "subtitle": "Thick scaly raised plaques",
    },
    "healthy_sample": {
        "bg_color": (120, 170, 120),
        "accent":   (70,  190, 100),
        "label":    "HEALTHY",
        "subtitle": "Normal, clear skin",
    },
}


def make_sample(filename: str, cfg: dict, size: int = 400) -> None:
    """Draw a gradient image that visually represents each class."""
    img = Image.new("RGB", (size, size), cfg["bg_color"])
    draw = ImageDraw.Draw(img)

    # Gradient effect via horizontal bands
    for y in range(size):
        t = y / size
        r = int(cfg["bg_color"][0] * (1 - t) + cfg["accent"][0] * t)
        g = int(cfg["bg_color"][1] * (1 - t) + cfg["accent"][1] * t)
        b = int(cfg["bg_color"][2] * (1 - t) + cfg["accent"][2] * t)
        draw.line([(0, y), (size, y)], fill=(r, g, b))

    # Decorative circles (simulate lesions / texture)
    import random
    random.seed(42)
    for _ in range(30):
        x = random.randint(20, size - 20)
        y = random.randint(20, size - 20)
        r = random.randint(4, 18)
        alpha = random.randint(60, 130)
        dark = tuple(max(0, c - 40) for c in cfg["accent"])
        draw.ellipse([x - r, y - r, x + r, y + r], fill=dark)

    # Semi-transparent banner
    banner_h = 90
    banner_y = size // 2 - banner_h // 2
    for y in range(banner_y, banner_y + banner_h):
        draw.line([(0, y), (size, y)], fill=(0, 0, 0))  # black overlay

    # Label text
    try:
        # Try to load a truetype font; fall back to default if unavailable
        font_big = ImageFont.truetype("arial.ttf", 42)
        font_sm  = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font_big = ImageFont.load_default()
        font_sm  = ImageFont.load_default()

    # Class name
    text = cfg["label"]
    bbox = draw.textbbox((0, 0), text, font=font_big)
    tw = bbox[2] - bbox[0]
    draw.text(
        ((size - tw) // 2, banner_y + 10),
        text,
        fill=(255, 255, 255),
        font=font_big,
    )
    # Subtitle
    sub = cfg["subtitle"]
    sbbox = draw.textbbox((0, 0), sub, font=font_sm)
    sw = sbbox[2] - sbbox[0]
    draw.text(
        ((size - sw) // 2, banner_y + 60),
        sub,
        fill=(200, 200, 200),
        font=font_sm,
    )

    path = os.path.join(OUTPUT_DIR, f"{filename}.jpg")
    img.save(path, "JPEG", quality=90)
    print(f"  OK  Saved: {path}")


def main():
    print("=" * 50)
    print("  Generating sample test images …")
    print("=" * 50)
    for name, cfg in CLASSES.items():
        make_sample(name, cfg)
    print("\nAll sample images saved to  'sample_images/'")
    print("Use them to test the upload button in the Streamlit app.")


if __name__ == "__main__":
    main()
