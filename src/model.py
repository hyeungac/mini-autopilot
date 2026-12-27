"""Keras implementation of the notebook's spatial and temporal branches."""

import keras
from keras import layers

from .preprocessing import CLASSES, FRAME_SHAPE, WINDOW


def get_model():
    frames = keras.Input((WINDOW, *FRAME_SHAPE), name="frames")
    last = layers.Cropping3D(((WINDOW - 1, 0), 0, 0))(frames)
    spatial = layers.Reshape(FRAME_SHAPE)(last)
    spatial = layers.Conv2D(8, 15, padding="same", activation="relu")(spatial)
    spatial = layers.MaxPooling2D(2)(spatial)
    spatial = layers.Conv2D(16, 15, padding="same", activation="relu")(spatial)

    temporal = layers.Conv3D(16, 15, padding="same", activation="relu")(frames)
    temporal = layers.MaxPooling3D(2)(temporal)

    features = layers.Concatenate()([
        layers.Flatten()(layers.Dropout(0.5)(branch))
        for branch in (spatial, temporal)
    ])
    hidden = layers.Dense(8, activation="relu")(features)
    scores = layers.Dense(len(CLASSES), activation="softmax")(hidden)
    model = keras.Model(frames, scores, name="mini_autopilot")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
