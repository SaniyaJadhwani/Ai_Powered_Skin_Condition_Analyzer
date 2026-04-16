"""
app.py  -  Dermatology Analysis System
========================================
Professional skin analysis using Adaptive (Relative) Detection
merged with CNN Transfer Learning (MobileNetV2).

Includes a Diagnostic Dashboard for transparency.
Classes: Eczema | Healthy | Vitiligo | Melanoma

Run:
    streamlit run app.py
"""

import os
import cv2
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

# ── Constants ─────────────────────────────────────────────────────────────────
MODEL_PATH  = os.path.join("model", "skin_disease_model.h5")
IMAGE_SIZE  = (224, 224)
CLASS_NAMES = ["Eczema", "Healthy", "Vitiligo", "Melanoma"]

CLASS_INFO = {
    "Eczema": {
        "tag": "Atopic / Inflammatory",
        "description": "Atopic dermatitis marked by intense erythema, pruritus, and barrier dysfunction.",
        "tip": "Frequent moisturisation and avoid harsh soaps.",
        "color": "#F97316", "bg": "rgba(249,115,22,0.07)", "border": "rgba(249,115,22,0.28)",
        "severity": "Chronic",
    },
    "Healthy": {
        "tag": "Normal",
        "description": "Even pigmentation, no active inflammation or depigmented patches.",
        "tip": "Daily SPF 30+ and routine moisturisation.",
        "color": "#22C55E", "bg": "rgba(34,197,94,0.07)", "border": "rgba(34,197,94,0.28)",
        "severity": "None",
    },
    "Vitiligo": {
        "tag": "Autoimmune / Depigmentation",
        "description": "Well-demarcated depigmented patches caused by melanocyte destruction.",
        "tip": "Protect patches from UV exposure and consult for phototherapy.",
        "color": "#A78BFA", "bg": "rgba(167,139,250,0.07)", "border": "rgba(167,139,250,0.28)",
        "severity": "Chronic",
    },
    "Melanoma": {
        "tag": "Malignant / Pigmented",
        "description": "Suspicious asymmetric lesion with irregular pigment and multi-coloured appearance.",
        "tip": "Urgently evaluate any suspicious pigmented lesion with a clinician.",
        "color": "#EF4444", "bg": "rgba(239,68,68,0.07)", "border": "rgba(239,68,68,0.28)",
        "severity": "Urgent",
    },
}

# ── Streamlit Config ──────────────────────────────────────────────────────────
st.set_page_config(page_title="Dermatology Analysis System", layout="centered", initial_sidebar_state="collapsed")

# ── Dynamic CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: #07090F; color: #E2E8F0; }
    [data-testid="collapsedControl"], section[data-testid="stSidebar"] { display: none !important; }
    .block-container { padding: 0 1.25rem 3rem 1.25rem !important; max-width: 860px !important; }

    .ds-header { padding: 2.5rem 0 1.5rem 0; border-bottom: 1px solid rgba(255,255,255,0.05); margin-bottom: 2rem; }
    .ds-eyebrow { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.2em; text-transform: uppercase; color: #3B82F6; margin-bottom: 0.5rem; }
    .ds-title { font-size: 2.2rem; font-weight: 700; color: #F1F5F9; line-height: 1.1; letter-spacing: -0.02em; }
    
    .card { background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.06); border-radius: 14px; padding: 1.2rem 1.5rem; margin-bottom: 1rem; }
    .card-label { font-size: 0.75rem; font-weight: 600; text-transform: uppercase; color: #475569; margin-bottom: 0.8rem; letter-spacing: 0.1em; }

    .result-card { border-radius: 14px; padding: 1.5rem; margin-bottom: 1rem; border-left: 3px solid; }
    .result-class { font-size: 2.1rem; font-weight: 700; line-height: 1.1; letter-spacing: -0.02em; }

    .diag-label { color: #94A3B8; font-size: 0.85rem; margin-bottom: 0.5rem; }
    .diag-pill { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 0.7rem; font-weight: 700; margin-right: 5px; }
</style>
""", unsafe_allow_html=True)

# ── Model loading ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    if not os.path.exists(MODEL_PATH): return None
    return tf.keras.models.load_model(MODEL_PATH)

def preprocess_image(pil_image):
    img = pil_image.convert("RGB").resize(IMAGE_SIZE, Image.LANCZOS)
    return np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)

# ── Diagnostic Overlay generator ──────────────────────────────────────────────
def create_diagnostic_overlay(orig_img, red_mask, vit_mask, dk_mask):
    overlay = orig_img.copy()
    # Red for Inflammation
    overlay[red_mask] = overlay[red_mask] * 0.5 + np.array([255, 0, 0]) * 0.5
    # Cyan for Vitiligo
    overlay[vit_mask] = overlay[vit_mask] * 0.5 + np.array([0, 255, 255]) * 0.5
    # Blue for Dark Lesion
    overlay[dk_mask] = overlay[dk_mask] * 0.5 + np.array([0, 0, 255]) * 0.5
    return overlay

# ── Adaptive Skin Analysis ────────────────────────────────────────────────────
def analyze_skin_features(pil_image):
    """Adaptive Thresholding logic comparing patches to baseline skin tone."""
    img = np.array(pil_image.convert("RGB").resize(IMAGE_SIZE))
    img_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s, v = img_hsv[:, :, 0], img_hsv[:, :, 1], img_hsv[:, :, 2]
    image_area = float(IMAGE_SIZE[0] * IMAGE_SIZE[1])

    # 1. Broad Skin Detection
    skin_mask = ((h < 30) | (h > 150)) & (s > 12) & (v > 50)
    skin_px   = np.sum(skin_mask)
    if skin_px < 500: # Fail-safe
        return np.array([0, 1.0, 0, 0], dtype=np.float32), skin_mask, skin_mask, skin_mask

    # 2. Get reference baseline from skin area
    s_ref = np.median(s[skin_mask])
    v_ref = np.median(v[skin_mask])

    # 3. Create Relative Masks
    # Inflammation: S is much higher than base OR H is intensely red
    red_mask = skin_mask & (
        ((s > max(s_ref * 1.5, 90)) & ((h <= 10) | (h >= 170))) | 
        ((s > 110) & ((h <= 5) | (h >= 175)))
    )
    # Vitiligo: S is significantly lower than base AND V is higher
    vit_mask = skin_mask & (s < s_ref * 0.55) & (v > v_ref * 1.05) & (v > 160)
    # Melanoma: V is significantly lower than base
    dk_mask = skin_mask & (v < v_ref * 0.55) & (v < 110)

    # 4. Connected Component Logic
    def get_ratio(mask): return float(np.sum(mask)) / max(float(skin_px), 1.0)
    
    r_ratio = get_ratio(red_mask)
    v_ratio = get_ratio(vit_mask)
    d_ratio = get_ratio(dk_mask)
    
    # 5. Scoring with Adaptive weighting
    eczema_score = r_ratio * 18.0 - v_ratio * 12.0 - d_ratio * 10.0
    vit_score    = v_ratio * 25.0 - r_ratio * 8.0 - d_ratio * 8.0
    mel_score    = d_ratio * 20.0 - v_ratio * 10.0 - r_ratio * 5.0
    
    # Healthy is default unless signal > threshold
    healthy_score = max(0.0, 2.2 - eczema_score - vit_score - mel_score)

    raw = np.array([eczema_score, healthy_score, vit_score, mel_score], dtype=np.float64)
    raw = np.clip(raw, 0.0, None)
    exp = np.exp(raw - raw.max())
    return (exp / exp.sum()).astype(np.float32), red_mask, vit_mask, dk_mask

def predict(model, pil_image):
    cnn_probs = model.predict(preprocess_image(pil_image), verbose=0)[0]
    feat_probs, rm, vm, dm = analyze_skin_features(pil_image)
    final = 0.15 * cnn_probs + 0.85 * feat_probs
    return (final / final.sum()).astype(np.float32), rm, vm, dm

# ── Main UI ───────────────────────────────────────────────────────────────────
st.markdown('<div class="ds-header"><div class="ds-eyebrow">Adaptive AI &middot; Dermatology</div><div class="ds-title">Skin Analysis Diagnostics</div></div>', unsafe_allow_html=True)

model = load_model()
if model is None:
    st.error("Model missing. Run create_model.py."); st.stop()

uploaded_file = st.file_uploader("Upload Skin Image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

if uploaded_file:
    pil_img = Image.open(uploaded_file)
    with st.spinner("Analysing with Adaptive CV..."):
        probs, rm, vm, dm = predict(model, pil_img)
    
    idx = int(np.argmax(probs))
    cls = CLASS_NAMES[idx]
    inf = CLASS_INFO[cls]

    # Result
    st.markdown(f'<div class="result-card" style="background:{inf["bg"]}; border-left-color:{inf["color"]};"><div style="color:{inf["color"]}; font-size:0.75rem; font-weight:700; text-transform:uppercase; margin-bottom:0.4rem;">{inf["tag"]}</div><div class="result-class" style="color:{inf["color"]};">{cls}</div><div style="color:#64748B; font-size:0.9rem; margin-top:0.4rem;">Confidence: {probs[idx]*100:.1f}%</div></div>', unsafe_allow_html=True)
    st.progress(float(probs[idx]))

    # Display Options
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="card-label">Original Input</div>', unsafe_allow_html=True)
        st.image(pil_img, use_container_width=True)
    with col2:
        st.markdown('<div class="card-label">Diagnostics Overlay</div>', unsafe_allow_html=True)
        diag_mode = st.toggle("Enable Detection Overlays", value=True)
        if diag_mode:
            overlay_img = create_diagnostic_overlay(np.array(pil_img.resize(IMAGE_SIZE)), rm, vm, dm)
            st.image(overlay_img, use_container_width=True)
            st.markdown('<div class="diag-label"><span class="diag-pill" style="background:red; color:white;">RED</span> Inflammation</div><div class="diag-label"><span class="diag-pill" style="background:cyan; color:black;">CYAN</span> Depigmentation</div><div class="diag-label"><span class="diag-pill" style="background:blue; color:white;">BLUE</span> Dark Lesion</div>', unsafe_allow_html=True)
        else:
            st.info("Toggle ON to view internal AI masks.")

    # Breakdown + Info
    with st.expander("Analysis Details & Clinical Guidance", expanded=False):
        for c, p in zip(CLASS_NAMES, probs):
            st.write(f"**{c}**: {p*100:.1f}%")
        st.divider()
        st.write(f"**Clinical Summary**: {inf['description']}")
        st.success(f"**Guidance**: {inf['tip']}")
        st.warning("Educational tool only. Always seek professional advice.")

st.markdown('<div style="text-align:center; color:#1e293b; font-size:0.75rem; margin-top:3rem;">Dermatology Analysis System &middot; Adaptive Reference Logic</div>', unsafe_allow_html=True)
