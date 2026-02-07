import os

base_path = "dataset/train"

for cls in os.listdir(base_path):
    print(cls, ":", len(os.listdir(os.path.join(base_path, cls))))
