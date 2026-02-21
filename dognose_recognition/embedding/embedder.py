import tensorflow as tf
import numpy as np
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "../model/original.h5")

full_model = tf.keras.models.load_model(MODEL_PATH, compile=False)
backbone = full_model.get_layer("model")

def l2_normalize(v):
    return v / (np.linalg.norm(v) + 1e-12)

def get_embedding(img_96x96x1):
    if img_96x96x1.ndim == 3:
        img_96x96x1 = img_96x96x1[None, ...]

    feat = backbone.predict(img_96x96x1, verbose=0)
    vec = feat.reshape(-1).astype(np.float32)

    return l2_normalize(vec)
