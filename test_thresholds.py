import cv2
import numpy as np
import os

def analyze(img_path):
    img = cv2.imread(img_path)
    if img is None: return
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s, v = img_hsv[:,:,0], img_hsv[:,:,1], img_hsv[:,:,2]
    
    # Current thresholds in app.py
    red_mask = ((h <= 12) | (h >= 165)) & (s > 48) & (v > 55)
    skin_mask   = ((h < 25) | (h > 150)) & (s > 15) & (s < 185) & (v > 75)
    
    red_px = np.sum(red_mask)
    skin_px = np.sum(skin_mask)
    ratio = red_px / max(skin_px, 1)
    
    print(f"Image: {os.path.basename(img_path)}")
    print(f"  Skin Pixels: {skin_px}")
    print(f"  Red Pixels: {red_px} (Ratio: {ratio:.4f})")
    
    # Stats for interest
    if skin_px > 0:
        h_skin = h[skin_mask]
        print(f"  Skin Hue Median: {np.median(h_skin)}, P10: {np.percentile(h_skin, 10)}, P90: {np.percentile(h_skin, 90)}")

for f in ['healthy_new.jpg', 'eczema_new.jpg', 'vitiligo_new.jpg', 'melanoma_new.jpg']:
    analyze(f"sample_images/{f}")
