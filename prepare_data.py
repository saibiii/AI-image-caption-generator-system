"""
prepare_data.py
Step 2.3 - Prepare and split data for training

WHAT THIS FILE DOES:
  1. Loads cleaned captions and image features
  2. Splits into Train / Validation / Test sets
  3. Finds the maximum caption length
  4. Saves split data ready for model training

HOW TO RUN:
  python prepare_data.py
"""

import os
import pickle
import random

OUTPUT_DIR = "processed_data"

# ─────────────────────────────────────────────
#  STEP 1: Load all processed data
# ─────────────────────────────────────────────
def load_data():
    print("\n[1/4] Loading processed data...")

    with open(os.path.join(OUTPUT_DIR, "cleaned_captions.pkl"), "rb") as f:
        captions = pickle.load(f)

    with open(os.path.join(OUTPUT_DIR, "image_features.pkl"), "rb") as f:
        features = pickle.load(f)

    with open(os.path.join(OUTPUT_DIR, "word2idx.pkl"), "rb") as f:
        word2idx = pickle.load(f)

    with open(os.path.join(OUTPUT_DIR, "idx2word.pkl"), "rb") as f:
        idx2word = pickle.load(f)

    print(f"      Captions loaded  : {len(captions)} images")
    print(f"      Features loaded  : {len(features)} images")
    print(f"      Vocabulary size  : {len(word2idx)} words")
    return captions, features, word2idx, idx2word


# ─────────────────────────────────────────────
#  STEP 2: Keep only images that have BOTH
#          captions AND features
# ─────────────────────────────────────────────
def get_common_images(captions, features):
    print("\n[2/4] Matching captions with features...")

    caption_imgs = set(captions.keys())
    feature_imgs = set(features.keys())
    common       = caption_imgs & feature_imgs

    print(f"      Images with captions : {len(caption_imgs)}")
    print(f"      Images with features : {len(feature_imgs)}")
    print(f"      Matched images       : {len(common)}")
    return list(common)


# ─────────────────────────────────────────────
#  STEP 3: Split into Train / Val / Test
# ─────────────────────────────────────────────
def split_data(image_list):
    print("\n[3/4] Splitting data...")

    # Shuffle for randomness
    random.seed(42)
    random.shuffle(image_list)

    total      = len(image_list)
    train_end  = int(total * 0.75)   # 75% train
    val_end    = int(total * 0.875)  # 12.5% val

    train_imgs = image_list[:train_end]
    val_imgs   = image_list[train_end:val_end]
    test_imgs  = image_list[val_end:]

    print(f"      Total images  : {total}")
    print(f"      Train set     : {len(train_imgs)} images")
    print(f"      Val set       : {len(val_imgs)} images")
    print(f"      Test set      : {len(test_imgs)} images")

    return train_imgs, val_imgs, test_imgs


# ─────────────────────────────────────────────
#  STEP 4: Find max caption length
# ─────────────────────────────────────────────
def get_max_length(captions, image_list):
    max_len = 0
    for img in image_list:
        for cap in captions[img]:
            length = len(cap.split())
            if length > max_len:
                max_len = length
    print(f"\n      Max caption length : {max_len} words")
    return max_len


# ─────────────────────────────────────────────
#  STEP 5: Save everything
# ─────────────────────────────────────────────
def save_splits(train_imgs, val_imgs, test_imgs, max_length):
    print("\n[4/4] Saving splits...")

    with open(os.path.join(OUTPUT_DIR, "train_imgs.pkl"), "wb") as f:
        pickle.dump(train_imgs, f)

    with open(os.path.join(OUTPUT_DIR, "val_imgs.pkl"), "wb") as f:
        pickle.dump(val_imgs, f)

    with open(os.path.join(OUTPUT_DIR, "test_imgs.pkl"), "wb") as f:
        pickle.dump(test_imgs, f)

    with open(os.path.join(OUTPUT_DIR, "max_length.pkl"), "wb") as f:
        pickle.dump(max_length, f)

    print(f"      Saved train_imgs.pkl  ({len(train_imgs)} images)")
    print(f"      Saved val_imgs.pkl    ({len(val_imgs)} images)")
    print(f"      Saved test_imgs.pkl   ({len(test_imgs)} images)")
    print(f"      Saved max_length.pkl  (value: {max_length})")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":

    print("=" * 55)
    print("  IMAGE CAPTION GENERATOR - Prepare Data")
    print("=" * 55)

    captions, features, word2idx, idx2word = load_data()
    image_list = get_common_images(captions, features)
    train_imgs, val_imgs, test_imgs = split_data(image_list)
    max_length = get_max_length(captions, train_imgs)
    save_splits(train_imgs, val_imgs, test_imgs, max_length)

    print("\n" + "=" * 55)
    print("  Data preparation complete!")
    print(f"  Train : {len(train_imgs)} images")
    print(f"  Val   : {len(val_imgs)} images")
    print(f"  Test  : {len(test_imgs)} images")
    print(f"  Max caption length : {max_length}")
    print("=" * 55)
