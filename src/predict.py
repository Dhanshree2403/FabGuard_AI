import sys
print("🚀 SCRIPT STARTED", flush=True)

import tensorflow as tf
import numpy as np
import os

print("✅ TensorFlow imported", flush=True)

MODEL_PATH = "models/fabguard_edge_cnn.h5"
IMG_SIZE = (224, 224)
CLASS_NAMES = ["crack", "normal", "particle", "scratch"]

if len(sys.argv) < 2:
    print("❌ Usage: python src/predict.py <image_path>", flush=True)
    sys.exit(1)

image_path = sys.argv[1]
print("📂 Image path:", image_path, flush=True)

if not os.path.exists(image_path):
    print("❌ Image not found", flush=True)
    sys.exit(1)

print("🔹 Loading model...", flush=True)
model = tf.keras.models.load_model(MODEL_PATH)

print("🔹 Loading image...", flush=True)
img = tf.keras.preprocessing.image.load_img(image_path, target_size=IMG_SIZE)
img_array = tf.keras.preprocessing.image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255.0

print("🔹 Predicting...", flush=True)
pred = model.predict(img_array)

idx = np.argmax(pred)
print("✅ Prediction:", CLASS_NAMES[idx], flush=True)
print("📊 Confidence:", float(np.max(pred) * 100), "%", flush=True)