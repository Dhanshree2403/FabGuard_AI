import tensorflow as tf
from train import build_model

# Create fake image batch
dummy_images = tf.random.uniform((1, 224, 224, 3))

model = build_model()
pred = model(dummy_images)

print("Prediction shape:", pred.shape)
print("Prediction:", pred.numpy())
