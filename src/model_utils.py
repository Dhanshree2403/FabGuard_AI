import os

def save_model(model, path="models/model.h5"):
    os.makedirs("models", exist_ok=True)
    model.save(path)
    print(f"Model saved at {path}")

def load_model(path="models/model.h5"):
    if os.path.exists(path):
        from tensorflow.keras.models import load_model
        return load_model(path)
    else:
        print("Model file not found.")
        return None
