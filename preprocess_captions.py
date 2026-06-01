"""
=============================================================
  preprocess_captions.py
  Step 2.1 — Clean and prepare captions from Flickr8k
=============================================================

WHAT THIS FILE DOES:
  1. Reads captions.txt from Flickr8k
  2. Cleans every caption (lowercase, remove punctuation)
  3. Adds <start> and <end> tokens
  4. Removes rare words (appearing < 5 times)
  5. Builds a vocabulary (word -> index mapping)
  6. Saves cleaned captions to a file

HOW TO RUN:
  python preprocess_captions.py

REQUIREMENTS:
  pip install numpy
  (No special libraries needed — uses Python built-ins mostly)
=============================================================
"""

import os
import re
import string
import pickle
from collections import Counter


# ─────────────────────────────────────────────
#  STEP 1: Set your Flickr8k folder path here
# ─────────────────────────────────────────────
FLICKR8K_PATH = "flickr8k"                         # folder where you extracted the dataset
CAPTIONS_FILE = os.path.join(FLICKR8K_PATH, "captions.txt")
OUTPUT_DIR    = "processed_data"                   # folder where results will be saved

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
#  STEP 2: Load captions from file
# ─────────────────────────────────────────────
def load_captions(filepath):
    """
    Reads captions.txt and returns a dictionary:
        { "image_name.jpg": ["caption1", "caption2", ...] }
    """
    captions_dict = {}

    with open(filepath, "r") as f:
        lines = f.readlines()

    # Skip the header line if it exists (some versions have a header)
    for i, line in enumerate(lines):
        line = line.strip()
        if not line or line.startswith("image"):   # skip empty or header
            continue

        # Split on first comma only
        parts = line.split(",", 1)
        if len(parts) != 2:
            continue

        image_name, caption = parts[0].strip(), parts[1].strip()

        if image_name not in captions_dict:
            captions_dict[image_name] = []

        captions_dict[image_name].append(caption)

    return captions_dict


# ─────────────────────────────────────────────
#  STEP 3: Clean a single caption
# ─────────────────────────────────────────────
def clean_caption(caption):
    """
    Cleans one caption string:
        - Lowercase
        - Remove punctuation
        - Remove numbers
        - Remove extra spaces
        - Add <start> and <end> tokens
    """
    caption = caption.lower()
    caption = caption.translate(str.maketrans("", "", string.punctuation))
    caption = re.sub(r"\d+", "", caption)
    caption = caption.strip()
    caption = re.sub(r"\s+", " ", caption)
    caption = " ".join([w for w in caption.split() if len(w) > 1 or w == "a"])
    caption = "<start> " + caption + " <end>"
    return caption


# ─────────────────────────────────────────────
#  STEP 4: Clean all captions
# ─────────────────────────────────────────────
def clean_all_captions(captions_dict):
    cleaned = {}
    for image_name, caption_list in captions_dict.items():
        cleaned[image_name] = []
        for caption in caption_list:
            cleaned_cap = clean_caption(caption)
            cleaned[image_name].append(cleaned_cap)
    return cleaned


# ─────────────────────────────────────────────
#  STEP 5: Build vocabulary
# ─────────────────────────────────────────────
def build_vocabulary(captions_dict, min_word_freq=5):
    word_counts = Counter()
    for caption_list in captions_dict.values():
        for caption in caption_list:
            words = caption.split()
            word_counts.update(words)

    print(f"\n  Total unique words before filtering : {len(word_counts)}")

    vocab = [word for word, count in word_counts.items() if count >= min_word_freq]
    print(f"  Words kept (frequency >= {min_word_freq})  : {len(vocab)}")

    special_tokens = ["<pad>", "<unk>", "<start>", "<end>"]
    vocab = special_tokens + sorted(vocab)

    word2idx = {word: idx for idx, word in enumerate(vocab)}
    idx2word = {idx: word for word, idx in word2idx.items()}

    return word2idx, idx2word


# ─────────────────────────────────────────────
#  STEP 6: Save everything to disk
# ─────────────────────────────────────────────
def save_data(cleaned_captions, word2idx, idx2word):
    captions_path = os.path.join(OUTPUT_DIR, "cleaned_captions.pkl")
    with open(captions_path, "wb") as f:
        pickle.dump(cleaned_captions, f)
    print(f"\n  Saved cleaned captions  → {captions_path}")

    word2idx_path = os.path.join(OUTPUT_DIR, "word2idx.pkl")
    with open(word2idx_path, "wb") as f:
        pickle.dump(word2idx, f)
    print(f"  Saved word2idx mapping  → {word2idx_path}")

    idx2word_path = os.path.join(OUTPUT_DIR, "idx2word.pkl")
    with open(idx2word_path, "wb") as f:
        pickle.dump(idx2word, f)
    print(f"  Saved idx2word mapping  → {idx2word_path}")


# ─────────────────────────────────────────────
#  MAIN — Run everything
# ─────────────────────────────────────────────
if __name__ == "__main__":

    print("=" * 55)
    print("  IMAGE CAPTION GENERATOR — Caption Preprocessing")
    print("=" * 55)

    print("\n[1/4] Loading captions...")
    captions = load_captions(CAPTIONS_FILE)
    print(f"  Loaded captions for {len(captions)} images")
    print(f"  Captions per image  : {len(list(captions.values())[0])}")

    sample_image = list(captions.keys())[0]
    print(f"\n  Example (RAW):")
    for cap in captions[sample_image][:2]:
        print(f"    {cap}")

    print("\n[2/4] Cleaning captions...")
    cleaned_captions = clean_all_captions(captions)

    print(f"\n  Example (CLEANED):")
    for cap in cleaned_captions[sample_image][:2]:
        print(f"    {cap}")

    print("\n[3/4] Building vocabulary...")
    word2idx, idx2word = build_vocabulary(cleaned_captions, min_word_freq=5)
    print(f"  Final vocabulary size : {len(word2idx)} words")

    sample_words = list(word2idx.items())[2:8]
    print(f"\n  Sample vocab entries  : {sample_words}")

    print("\n[4/4] Saving processed data...")
    save_data(cleaned_captions, word2idx, idx2word)

    print("\n" + "=" * 55)
    print("  Preprocessing complete!")
    print(f"  Vocabulary size : {len(word2idx)}")
    print(f"  Total images    : {len(cleaned_captions)}")
    print("=" * 55)
