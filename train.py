import os
import pickle
import numpy as np

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from model import build_model

OUTPUT_DIR = "processed_data"
MODELS_DIR = "saved_models"
BATCH_SIZE = 64
EPOCHS     = 30

os.makedirs(MODELS_DIR, exist_ok=True)


def load_all_data():
    print("\n[1/4] Loading data...")
    with open(os.path.join(OUTPUT_DIR, "cleaned_captions.pkl"), "rb") as f:
        captions = pickle.load(f)
    with open(os.path.join(OUTPUT_DIR, "image_features.pkl"), "rb") as f:
        features = pickle.load(f)
    with open(os.path.join(OUTPUT_DIR, "word2idx.pkl"), "rb") as f:
        word2idx = pickle.load(f)
    with open(os.path.join(OUTPUT_DIR, "idx2word.pkl"), "rb") as f:
        idx2word = pickle.load(f)
    with open(os.path.join(OUTPUT_DIR, "train_imgs.pkl"), "rb") as f:
        train_imgs = pickle.load(f)
    with open(os.path.join(OUTPUT_DIR, "val_imgs.pkl"), "rb") as f:
        val_imgs = pickle.load(f)
    with open(os.path.join(OUTPUT_DIR, "max_length.pkl"), "rb") as f:
        max_length = pickle.load(f)

    vocab_size = len(word2idx)
    print(f"      Train images    : {len(train_imgs)}")
    print(f"      Val images      : {len(val_imgs)}")
    print(f"      Vocabulary size : {vocab_size}")
    print(f"      Max caption len : {max_length}")
    return captions, features, word2idx, idx2word, train_imgs, val_imgs, max_length, vocab_size


def data_generator(image_list, captions, features, word2idx, max_length, vocab_size, batch_size):
    unk_idx = word2idx.get('<unk>', 1)
    while True:
        shuffled = image_list.copy()
        np.random.shuffle(shuffled)
        X1, X2, y = [], [], []

        for image_name in shuffled:
            if image_name not in features:
                continue
            feature = np.array(features[image_name], dtype=np.float32).flatten()

            for caption in captions[image_name]:
                seq = [word2idx.get(w, unk_idx) for w in caption.split()]
                seq = [min(idx, vocab_size - 1) for idx in seq]

                for i in range(1, len(seq)):
                    in_seq  = seq[:i]
                    out_seq = seq[i]
                    in_seq  = in_seq + [0] * (max_length - len(in_seq))
                    in_seq  = in_seq[:max_length]
                    out_vec = to_categorical(out_seq, num_classes=vocab_size)
                    X1.append(feature)
                    X2.append(np.array(in_seq, dtype=np.int32))
                    y.append(out_vec)

                    if len(X1) == batch_size:
                        yield (np.stack(X1), np.stack(X2)), np.stack(y)
                        X1, X2, y = [], [], []

        if X1:
            yield (np.stack(X1), np.stack(X2)), np.stack(y)


def count_samples(image_list, captions):
    count = 0
    for image_name in image_list:
        if image_name in captions:
            for caption in captions[image_name]:
                count += len(caption.split()) - 1
    return count


if __name__ == "__main__":

    print("=" * 55)
    print("  IMAGE CAPTION GENERATOR - Training")
    print("=" * 55)

    captions, features, word2idx, idx2word, \
    train_imgs, val_imgs, max_length, vocab_size = load_all_data()

    print("\n[2/4] Building model...")
    model = build_model(vocab_size, max_length)
    print("      Model ready!")

    print("\n[3/4] Counting training samples...")
    train_samples = count_samples(train_imgs, captions)
    val_samples   = count_samples(val_imgs,   captions)
    train_steps   = max(1, train_samples // BATCH_SIZE)
    val_steps     = max(1, val_samples   // BATCH_SIZE)
    print(f"      Train samples    : {train_samples:,}")
    print(f"      Val samples      : {val_samples:,}")
    print(f"      Train steps/epoch: {train_steps}")
    print(f"      Val steps/epoch  : {val_steps}")

    output_sig = (
        (
            tf.TensorSpec(shape=(None, 2048),       dtype=tf.float32),
            tf.TensorSpec(shape=(None, max_length),  dtype=tf.int32)
        ),
        tf.TensorSpec(shape=(None, vocab_size), dtype=tf.float32)
    )

    train_ds = tf.data.Dataset.from_generator(
        lambda: data_generator(train_imgs, captions, features, word2idx, max_length, vocab_size, BATCH_SIZE),
        output_signature=output_sig
    ).prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_generator(
        lambda: data_generator(val_imgs, captions, features, word2idx, max_length, vocab_size, BATCH_SIZE),
        output_signature=output_sig
    ).prefetch(tf.data.AUTOTUNE)

    callbacks = [
        ModelCheckpoint(
            filepath       = os.path.join(MODELS_DIR, "best_model.keras"),
            monitor        = 'val_loss',
            save_best_only = True,
            verbose        = 1
        ),
        EarlyStopping(
            monitor              = 'val_loss',
            patience             = 8,
            verbose              = 1,
            restore_best_weights = True
        ),
        ReduceLROnPlateau(
            monitor  = 'val_loss',
            factor   = 0.5,
            patience = 4,
            verbose  = 1,
            min_lr   = 0.00001
        )
    ]

    print("\n[4/4] Starting training...")
    print(f"      Epochs     : {EPOCHS}")
    print(f"      Batch size : {BATCH_SIZE}")
    print("      Best model -> saved_models/best_model.keras")
    print("\n" + "=" * 55)

    history = model.fit(
        train_ds,
        steps_per_epoch  = train_steps,
        epochs           = EPOCHS,
        validation_data  = val_ds,
        validation_steps = val_steps,
        callbacks        = callbacks,
        verbose          = 1
    )

    model.save(os.path.join(MODELS_DIR, "final_model.keras"))

    print("\n" + "=" * 55)
    print("  Training complete!")
    print("  Best model : saved_models/best_model.keras")
    print("  Final model: saved_models/final_model.keras")
    print("=" * 55)
