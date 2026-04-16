# Skin Disease Classification using CNN
## 6th Semester · MLDL Mini Project

---

## 📁 Project Structure

```
MLDLMiniProject3/
├── app.py                  ← Streamlit web application
├── create_model.py         ← Builds & saves the pretrained model
├── generate_samples.py     ← Generates sample test images
├── requirements.txt        ← Python dependencies
├── README.md               ← This file
├── model/
│   └── skin_disease_model.h5   ← Auto-generated model file
└── sample_images/
    ├── acne_sample.jpg
    ├── eczema_sample.jpg
    ├── psoriasis_sample.jpg
    └── healthy_sample.jpg
```

---

## 🧠 Model Architecture

| Layer | Details |
|-------|---------|
| Base | **MobileNetV2** (pre-trained on ImageNet, frozen) |
| Pooling | GlobalAveragePooling2D |
| Dense | 256 units · **ReLU** activation |
| Dropout | Rate: 0.4 |
| Output | 4 units · **Softmax** activation |
| Loss | Categorical Cross-Entropy |
| Optimizer | **Adam** |

### Disease Classes
| # | Class | Description |
|---|-------|-------------|
| 0 | Acne | Red pimples, whiteheads, papules |
| 1 | Eczema | Dry, inflamed, itchy patches |
| 2 | Psoriasis | Thick, scaly, raised plaques |
| 3 | Healthy | Normal, clear skin |

---

## 🚀 Quick Start (Step-by-Step)

### Step 1 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Generate the Model (run once)
```bash
python create_model.py
```
This downloads MobileNetV2 ImageNet weights and saves the model to `model/skin_disease_model.h5`.

### Step 3 — Generate Sample Test Images (optional)
```bash
python generate_samples.py
```

### Step 4 — Run the App
```bash
streamlit run app.py
```
Open your browser at **http://localhost:8501**

---

## ⚙️ Technical Details

- **Framework**: TensorFlow 2.13 / Keras
- **Transfer Learning**: MobileNetV2 base frozen, custom head only
- **Input Size**: 224 × 224 pixels
- **Normalization**: Pixel values scaled to [0, 1]
- **Python**: 3.10

---

## ⚠️ Disclaimer

> This application is built for **educational purposes** as part of a 6th semester MLDL course project.
> It must **not** be used as a substitute for professional medical diagnosis.
> Always consult a qualified dermatologist.

---

*Built with ❤️ using TensorFlow, Keras, and Streamlit*
