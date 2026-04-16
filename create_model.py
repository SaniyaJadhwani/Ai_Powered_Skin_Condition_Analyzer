"""
create_model.py
---------------
Builds a skin disease classifier on top of MobileNetV2 (pretrained on ImageNet).
The base model weights are frozen; only the custom classification head contains
random weights.  This script saves the full architecture + weights to
model/skin_disease_model.h5 so that app.py can load it instantly without training.

Run once:
    python create_model.py
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

# ── Config ──────────────────────────────────────────────────────────────────
IMAGE_SIZE   = (224, 224)
NUM_CLASSES  = 4
CLASS_NAMES  = ["Acne", "Eczema", "Psoriasis", "Healthy"]
MODEL_DIR    = "model"
MODEL_PATH   = os.path.join(MODEL_DIR, "skin_disease_model.h5")
# ─────────────────────────────────────────────────────────────────────────────


def build_model() -> tf.keras.Model:
    """
    Transfer Learning architecture:
      MobileNetV2 (ImageNet weights, frozen)  ──►  GlobalAveragePooling2D
      ──►  Dense(256, ReLU)  ──►  Dropout(0.4)  ──►  Dense(4, Softmax)
    """
    # Base: MobileNetV2 pretrained on ImageNet (no top classifier)
    base_model = MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    # Freeze all base layers so we keep the pretrained feature extractor intact
    base_model.trainable = False

    # Custom classification head
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="image_input")
    x = base_model(inputs, training=False)            # frozen feature maps
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, activation="relu", name="fc1")(x)
    x = layers.Dropout(0.4, name="dropout")(x)
    outputs = layers.Dense(
        NUM_CLASSES, activation="softmax", name="predictions"
    )(x)

    model = models.Model(inputs, outputs, name="SkinDiseaseClassifier")

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=" * 60)
    print("  Building Skin Disease Classifier (MobileNetV2 backbone)")
    print("=" * 60)

    print("\n[1/3]  Loading MobileNetV2 pretrained weights from ImageNet ...")
    model = build_model()
    model.summary()

    print(f"\n[2/3]  Saving model -> {MODEL_PATH} ...")
    model.save(MODEL_PATH)

    print(f"\n[3/3]  Verifying saved model ...")
    loaded = tf.keras.models.load_model(MODEL_PATH)
    dummy  = np.zeros((1, *IMAGE_SIZE, 3), dtype=np.float32)
    pred   = loaded.predict(dummy, verbose=0)
    print(f"       Test prediction shape : {pred.shape}  OK")
    print(f"       Predicted class index : {np.argmax(pred[0])}")
    print(f"       Class probabilities   : {np.round(pred[0] * 100, 2)} %")

    print("\n" + "=" * 60)
    print(f"  Model saved successfully to  '{MODEL_PATH}'")
    print(f"  Classes  : {CLASS_NAMES}")
    print("  Run the app with:  streamlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
