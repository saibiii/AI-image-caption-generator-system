import os
import json
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Dense, LSTM, Embedding, Dropout,
    AdditiveAttention, Concatenate, GlobalAveragePooling1D,
    Reshape, RepeatVector, Multiply, Lambda, Flatten
)
from tensorflow.keras.models import Model
import tensorflow.keras.backend as K

def build_attention_model(vocab_size, max_length, embedding_dim=256, units=512):
    print("  Building Attention-based Caption Model...")

    # ── Image input ────────────────────────────────────────────────────────────
    # InceptionV3 gives us 2048-dim feature vector
    image_input = Input(shape=(2048,), name="image_input")
    
    # Project image features to match LSTM units
    image_dense = Dense(units, activation='relu', name="image_dense")(image_input)
    image_drop  = Dropout(0.3, name="image_dropout")(image_dense)
    
    # Reshape for attention: (batch, 1, units)
    image_reshape = Reshape((1, units), name="image_reshape")(image_drop)

    # ── Text input ─────────────────────────────────────────────────────────────
    text_input = Input(shape=(max_length,), name="text_input")
    
    # Embedding layer: word -> dense vector
    text_embed = Embedding(
        input_dim    = vocab_size,
        output_dim   = embedding_dim,
        mask_zero    = True,
        name         = "text_embedding"
    )(text_input)
    text_drop = Dropout(0.3, name="text_dropout")(text_embed)

    # ── LSTM encodes the caption sequence ──────────────────────────────────────
    lstm_out = LSTM(
        units,
        return_sequences = True,
        name             = "lstm"
    )(text_drop)

    # ── Attention mechanism ────────────────────────────────────────────────────
    # Query: LSTM output (what we've generated so far)
    # Value: Image features (what to look at)
    attention_layer = AdditiveAttention(name="attention")
    
    # Apply attention: LSTM output attends to image features
    context = attention_layer([lstm_out, image_reshape])
    
    # ── Merge context + LSTM output ────────────────────────────────────────────
    merged = Concatenate(name="merge")([lstm_out, context])
    
    # Pool across time steps
    pooled = GlobalAveragePooling1D(name="pool")(merged)
    
    # ── Output layers ──────────────────────────────────────────────────────────
    dense1 = Dense(units, activation='relu', name="dense1")(pooled)
    drop1  = Dropout(0.3, name="dropout1")(dense1)
    dense2 = Dense(256,   activation='relu', name="dense2")(drop1)
    
    # Final prediction: one probability per word in vocabulary
    output = Dense(vocab_size, activation='softmax', name="output")(dense2)

    # ── Build model ────────────────────────────────────────────────────────────
    model = Model(
        inputs  = [image_input, text_input],
        outputs = output,
        name    = "AttentionCaptionModel"
    )

    model.compile(
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001),
        loss      = 'categorical_crossentropy',
        metrics   = ['accuracy']
    )

    print("  Attention model built successfully!")
    print(f"  Parameters: {model.count_params():,}")
    return model


if __name__ == "__main__":
    # Quick test
    model = build_attention_model(vocab_size=2986, max_length=35)
    model.summary()
