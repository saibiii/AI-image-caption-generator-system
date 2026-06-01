import os
import pickle
import numpy as np
from tqdm import tqdm

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import Model

IMAGES_DIR  = "flickr8k\\Images"
OUTPUT_DIR  = "processed_data"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "image_features.pkl")

os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_inception_model():
    print("\n[1/3] Loading InceptionV3 model...")
    base_model = InceptionV3(weights='imagenet')
    model = Model(inputs=base_model.input, outputs=base_model.layers[-2].output)
    print("      Model loaded! Output shape:", model.output_shape)
    return model

def preprocess_image(image_path):
    img = load_img(image_path, target_size=(299, 299))
    img = img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    return img

def extract_all_features(model):
    print("\n[2/3] Extracting features from images...")
    print(f"      Looking in: {os.path.abspath(IMAGES_DIR)}")

    image_files = [
        f for f in os.listdir(IMAGES_DIR)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ]
    print(f"      Total images found: {len(image_files)}")
    print("      This will take 15-20 minutes. Please wait...\n")

    features = {}
    failed = []

    for image_name in tqdm(image_files, desc="Extracting", unit="img"):
        image_path = os.path.join(IMAGES_DIR, image_name)
        try:
            img = preprocess_image(image_path)
            feature = model.predict(img, verbose=0)
            features[image_name] = feature.flatten()
        except Exception as e:
            failed.append((image_name, str(e)))
            print(f"\n  Error on {image_name}: {e}")

    print(f"\n      Done! Extracted features for {len(features)} images")
    if failed:
        print(f"      Failed: {len(failed)} images")
        for name, err in failed[:3]:
            print(f"        {name}: {err}")
    return features

def save_features(features):
    print(f"\n[3/3] Saving to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(features, f)
    size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    print(f"      Saved! File size: {size_mb:.1f} MB")

if __name__ == "__main__":
    print("=" * 55)
    print("  IMAGE CAPTION GENERATOR - Feature Extraction")
    print("=" * 55)

    print(f"\nCurrent directory: {os.getcwd()}")
    print(f"Images directory : {os.path.abspath(IMAGES_DIR)}")
    print(f"Images exist     : {os.path.exists(IMAGES_DIR)}")

    if not os.path.exists(IMAGES_DIR):
        print(f"\n ERROR: Could not find: {IMAGES_DIR}")
        exit()

    sample = os.listdir(IMAGES_DIR)[:3]
    print(f"Sample files     : {sample}")

    model    = load_inception_model()
    features = extract_all_features(model)
    save_features(features)

    print("\n" + "=" * 55)
    print("  Feature extraction complete!")
    print(f"  Total images processed : {len(features)}")
    print(f"  Saved to               : {OUTPUT_FILE}")
    print("=" * 55)
