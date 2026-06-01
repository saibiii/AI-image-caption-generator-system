import os
import pickle

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, LSTM, Embedding, Dropout, Add
)

OUTPUT_DIR = "processed_data"

def load_settings():
    with open(os.path.join(OUTPUT_DIR, "word2idx.pkl"), "rb") as f:
        word2idx = pickle.load(f)
    with open(os.path.join(OUTPUT_DIR, "max_length.pkl"), "rb") as f:
        max_length = pickle.load(f)
    vocab_size = len(word2idx)
    print(f"  Vocabulary size : {vocab_size}")
    print(f"  Max caption len : {max_length}")
    return vocab_size, max_length


def build_model(vocab_size, max_length):
    print("\n  Building model...")

    # IMAGE branch
    image_input = Input(shape=(2048,), name="image_input")
    image_dense = Dense(256, activation='relu', name="image_dense")(image_input)
    image_drop  = Dropout(0.5, name="image_dropout")(image_dense)

    # TEXT branch
    text_input  = Input(shape=(max_length,), name="text_input")
    text_embed  = Embedding(
                    input_dim  = vocab_size,
                    output_dim = 256,
                    mask_zero  = True,
                    name       = "text_embedding"
                  )(text_input)
    text_drop   = Dropout(0.5, name="text_dropout")(text_embed)
    text_lstm   = LSTM(256, name="text_lstm")(text_drop)

    # MERGE
    merged = Add(name="merge")([image_drop, text_lstm])
    dense1 = Dense(256, activation='relu', name="dense1")(merged)
    output = Dense(vocab_size, activation='softmax', name="output")(dense1)

    model = Model(
        inputs  = [image_input, text_input],
        outputs = output,
        name    = "ImageCaptionModel"
    )

    from tensorflow.keras.optimizers import Adam
    model.compile(
        loss      = 'categorical_crossentropy',
        optimizer = Adam(learning_rate=0.0005),
        metrics   = ['accuracy']
    )

    return model


if __name__ == "__main__":
    print("=" * 55)
    print("  IMAGE CAPTION GENERATOR - Model")
    print("=" * 55)
    vocab_size, max_length = load_settings()
    model = build_model(vocab_size, max_length)
    model.summary()
    print(f"\n  Total parameters : {model.count_params():,}")
    print("\n  Model built successfully!")
