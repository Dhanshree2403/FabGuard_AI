import tensorflow as tf
from tensorflow.keras import layers, models
import os

# -----------------------------
# CONFIG (EDGE-AWARE)
# -----------------------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 8   # small but meaningful
SEED = 42

TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/val"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "fabguard_edge_cnn.h5")

os.makedirs(MODEL_DIR, exist_ok=True)

tf.random.set_seed(SEED)

# -----------------------------
# DATA LOADING
# -----------------------------
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = train_ds.class_names
num_classes = len(class_names)

print("Detected classes:", class_names)

# Performance optimizations (edge-aware pipeline)
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# -----------------------------
# CLASS WEIGHTS (IMPORTANT!)
# Handles real-world imbalance
# -----------------------------
class_counts = {
    "crack": 100,
    "normal": 60,
    "particle": 300,
    "scratch": 60
}

total = sum(class_counts.values())
class_weight = {}

for i, cls in enumerate(class_names):
    class_weight[i] = total / (len(class_names) * class_counts[cls])

print("Class weights:", class_weight)

# -----------------------------
# EDGE-FRIENDLY CNN MODEL
# -----------------------------
model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(224, 224, 3)),

    layers.Conv2D(16, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),

    layers.GlobalAveragePooling2D(),

    layers.Dense(64, activation="relu"),
    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# TRAINING
# -----------------------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weight
)

# -----------------------------
# SAVE MODEL
# -----------------------------
model.save(MODEL_PATH)

model_size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
print(f"Model saved to {MODEL_PATH}")
print(f"Model size: {model_size_mb:.2f} MB (Edge-friendly)")

# -----------------------------
# FINAL MESSAGE
# -----------------------------
print("Training complete. Ready for edge optimization (TFLite / NXP eIQ).")