import os
import pickle
import numpy as np

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras.models import Model

OUTPUT_DIR = "processed_data"
MODELS_DIR = "saved_models"
IMAGES_DIR = "flickr8k\\Images"


def load_settings():
    print("\n[1/3] Loading vocabulary and settings...")
    with open(os.path.join(OUTPUT_DIR, "word2idx.pkl"), "rb") as f:
        word2idx = pickle.load(f)
    with open(os.path.join(OUTPUT_DIR, "idx2word.pkl"), "rb") as f:
        idx2word = pickle.load(f)
    with open(os.path.join(OUTPUT_DIR, "max_length.pkl"), "rb") as f:
        max_length = pickle.load(f)
    print(f"      Vocabulary size : {len(word2idx)}")
    print(f"      Max caption len : {max_length}")
    return word2idx, idx2word, max_length


def load_caption_model():
    print("\n[2/3] Loading trained model...")
    model_path = os.path.join(MODELS_DIR, "best_model.keras")
    if not os.path.exists(model_path):
        print(f"  ERROR: Model not found at {model_path}")
        exit()
    model = load_model(model_path)
    print("      Model loaded!")
    return model


def load_feature_extractor():
    print("\n[3/3] Loading InceptionV3...")
    base_model = InceptionV3(weights='imagenet')
    extractor  = Model(inputs=base_model.input, outputs=base_model.layers[-2].output)
    print("      Feature extractor ready!")
    return extractor


def extract_image_features(image_path, extractor):
    img     = load_img(image_path, target_size=(299, 299))
    img     = img_to_array(img)
    img     = np.expand_dims(img, axis=0)
    img     = preprocess_input(img)
    feature = extractor.predict(img, verbose=0)
    return feature.flatten().reshape(1, -1)


def generate_caption_beam_search(image_path, model, extractor, word2idx, idx2word, max_length, beam_width=3):
    """
    Beam search keeps the TOP 3 most likely captions at each step
    instead of just picking the single best word.
    This gives much more varied and accurate captions.
    """
    feature   = extract_image_features(image_path, extractor)
    start_idx = word2idx.get('<start>', 2)
    end_idx   = word2idx.get('<end>', 3)
    unk_idx   = word2idx.get('<unk>', 1)

    # Each beam: [sequence_of_indices, cumulative_log_probability]
    beams     = [([start_idx], 0.0)]
    completed = []

    for _ in range(max_length):
        new_beams = []

        for seq, score in beams:
            # Pad sequence
            padded = seq + [0] * (max_length - len(seq))
            padded = np.array(padded[:max_length]).reshape(1, -1)

            # Predict next word probabilities
            preds    = model.predict([feature, padded], verbose=0)[0]

            # Avoid zero probabilities
            preds    = np.clip(preds, 1e-9, None)

            # Get top beam_width predictions
            top_idxs = np.argsort(preds)[-beam_width:]

            for idx in top_idxs:
                new_seq   = seq + [idx]
                new_score = score + np.log(preds[idx])

                if idx == end_idx:
                    completed.append((new_seq, new_score))
                else:
                    new_beams.append((new_seq, new_score))

        if not new_beams:
            break

        # Keep only top beam_width beams
        new_beams.sort(key=lambda x: x[1], reverse=True)
        beams = new_beams[:beam_width]

    # Pick best completed sequence, or best beam if none completed
    all_candidates = completed if completed else beams
    all_candidates.sort(key=lambda x: x[1] / max(len(x[0]), 1), reverse=True)
    best_seq = all_candidates[0][0]

    # Convert indices to words
    words = []
    for idx in best_seq:
        word = idx2word.get(idx, '')
        if word in ('<start>', '<end>', '<pad>', '<unk>', ''):
            continue
        words.append(word)

    return ' '.join(words)


if __name__ == "__main__":

    print("=" * 55)
    print("  IMAGE CAPTION GENERATOR - Predict")
    print("=" * 55)

    word2idx, idx2word, max_length = load_settings()
    model     = load_caption_model()
    extractor = load_feature_extractor()

    print("\n" + "=" * 55)
    print("  Ready to generate captions!")
    print("=" * 55)

    import random
    all_images  = os.listdir(IMAGES_DIR)
    test_images = random.sample(all_images, 5)

    print("\n  Testing on 5 random images:\n")

    for i, image_name in enumerate(test_images, 1):
        image_path = os.path.join(IMAGES_DIR, image_name)
        caption    = generate_caption_beam_search(
                        image_path, model, extractor,
                        word2idx, idx2word, max_length,
                        beam_width=3
                     )
        print(f"  Image {i}: {image_name}")
        print(f"  Caption: {caption}")
        print()

    print("=" * 55)
    print("  Test your own image!")
    print("  Enter full path to image (or press Enter to skip)")
    print("=" * 55)

    user_input = input("\n  Image path: ").strip()
    if user_input and os.path.exists(user_input):
        caption = generate_caption_beam_search(
                    user_input, model, extractor,
                    word2idx, idx2word, max_length,
                    beam_width=3
                  )
        print(f"\n  Generated Caption: {caption}\n")
    elif user_input:
        print(f"\n  File not found: {user_input}")
