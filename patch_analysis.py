import re

with open('app.py', 'r', encoding='utf-8') as f:
    content = f.read()

new_func = r'''# -- Feature-based skin analysis -----------------------------------------------
def analyze_skin_features(pil_image):
    """
    Derive a probability vector from color + texture image features.

    Background detection uses BORDER-TOUCHING criterion:
      Real photo background (white wall/table) always reaches the image edge.
      Psoriasis silvery scale sits on skin in the centre, never at borders.

    Class discriminators:
      Acne      -> small isolated spots on MOSTLY NORMAL skin (low inflamed_frac)
      Eczema    -> the WHOLE visible skin area is inflamed   (high inflamed_frac)
      Psoriasis -> border-stripped silvery scale + rough scale texture
      Healthy   -> low inflammation, even skin tone
    """
    img = np.array(pil_image.convert("RGB").resize(IMAGE_SIZE))
    img_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s, v = img_hsv[:, :, 0], img_hsv[:, :, 1], img_hsv[:, :, 2]
    IH, IW  = img.shape[:2]
    image_area = float(IH * IW)

    # Red / inflamed areas (hue 0-12 and 165-180, OpenCV 0-180 scale)
    red_mask  = ((h <= 12) | (h >= 165)) & (s > 50) & (v > 55)
    red_ratio = float(np.mean(red_mask))

    # Brown / dark-red (eczema roughness) hue 8-22
    brown_mask  = (h > 8) & (h < 22) & (s > 45) & (v < 190)
    brown_ratio = float(np.mean(brown_mask))

    # White/silvery candidate mask
    white_cand = (s < 45) & (v > 195)
    wc_u8 = white_cand.astype(np.uint8)
    n_w, labels_w, stats_w, _ = cv2.connectedComponentsWithStats(wc_u8, connectivity=8)

    # BACKGROUND DETECTION: strip blobs that TOUCH the image border.
    # Real photo background reaches the edge; psoriasis scale sits in the centre.
    bg_labels = set()
    for i in range(1, n_w):
        x  = stats_w[i, cv2.CC_STAT_LEFT]
        y  = stats_w[i, cv2.CC_STAT_TOP]
        bw = stats_w[i, cv2.CC_STAT_WIDTH]
        bh = stats_w[i, cv2.CC_STAT_HEIGHT]
        area = stats_w[i, cv2.CC_STAT_AREA]
        touches_border = (x <= 1 or y <= 1 or (x + bw) >= IW - 1 or (y + bh) >= IH - 1)
        if area > 0.03 * image_area and touches_border:
            bg_labels.add(i)

    silver_mask = white_cand.copy()
    for lbl in bg_labels:
        silver_mask[labels_w == lbl] = False
    silver_ratio = float(np.mean(silver_mask))

    # Scale texture: std-dev of brightness WITHIN retained silver areas.
    # Psoriasis scale is bright but rough; plain background is smooth.
    if np.sum(silver_mask) > 50:
        scale_texture = float(np.std(v[silver_mask])) / 255.0
    else:
        scale_texture = 0.0

    # CC analysis on red regions
    red_u8 = red_mask.astype(np.uint8)
    n_labels, _, stats_r, _ = cv2.connectedComponentsWithStats(red_u8, connectivity=8)
    small_spots    = sum(1 for i in range(1, n_labels)
                         if 15  < stats_r[i, cv2.CC_STAT_AREA] <  500)
    medium_patches = sum(1 for i in range(1, n_labels)
                         if 500 <= stats_r[i, cv2.CC_STAT_AREA] < 3000)
    large_patches  = sum(1 for i in range(1, n_labels)
                         if stats_r[i, cv2.CC_STAT_AREA] >= 3000)

    # Skin region mask
    skin_mask   = ((h < 25) | (h > 150)) & (s > 15) & (s < 180) & (v > 80)
    skin_pixels = max(float(np.sum(skin_mask)), 1.0)

    # PRIMARY DISCRIMINATOR: fraction of skin that is red/inflamed
    #   Acne   -> spots on mostly-normal skin -> LOW  inflamed_skin_fraction
    #   Eczema -> whole area inflamed         -> HIGH inflamed_skin_fraction
    inflamed_skin_fraction = float(np.sum(red_mask & skin_mask)) / skin_pixels

    # Global texture roughness
    overall_std = float(np.std(img)) / 255.0

    # ACNE: small isolated spots, most skin is normal
    acne_score = (
        small_spots * 0.20
        + red_ratio * 2.0
        - inflamed_skin_fraction * 7.0
        - large_patches * 0.4
        + overall_std * 0.2
    )

    # ECZEMA: diffuse high inflammation, no silver scale
    eczema_score = (
        inflamed_skin_fraction * 10.0
        + brown_ratio * 4.0
        + medium_patches * 0.10
        + large_patches * 0.20
        + overall_std * 0.3
        - small_spots * 0.06
        - silver_ratio * 8.0
        - scale_texture * 5.0
    )

    # PSORIASIS: border-stripped silvery scale + rough texture + redness
    psoriasis_score = (
        silver_ratio  * 12.0
        + scale_texture * 8.0
        + red_ratio   * 2.0
        + overall_std * 0.5
    )

    # HEALTHY: even, low inflammation
    healthy_score = (
        max(0.0, 1.5
            - inflamed_skin_fraction * 10.0
            - brown_ratio * 5.0
            - silver_ratio * 6.0)
        + max(0.0, 0.5 - overall_std)
    )

    raw = np.array(
        [acne_score, eczema_score, psoriasis_score, healthy_score],
        dtype=np.float64
    )
    raw = np.clip(raw, 0.0, None)
    exp = np.exp(raw - raw.max())
    return (exp / exp.sum()).astype(np.float32)'''

# Find start of analyze_skin_features and end just before predict function
start_marker = '# \u2500\u2500 Feature-based skin analysis'
end_marker   = '\n\n\n# \u2500\u2500 Combined prediction'

start = content.find(start_marker)
end   = content.find(end_marker, start)

if start == -1 or end == -1:
    # try alternate markers
    start_marker2 = '# -- Feature-based skin analysis'
    start = content.find(start_marker2)
    print(f'start={start}, end={end}')
    print('Available markers around line 396:', content[start-20:start+80] if start != -1 else 'NOT FOUND')
else:
    new_content = content[:start] + new_func + content[end:]
    with open('app.py', 'w', encoding='utf-8') as f:
        f.write(new_content)
    print(f'SUCCESS: replaced function. New total lines: {new_content.count(chr(10))}')
