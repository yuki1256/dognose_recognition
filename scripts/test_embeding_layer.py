import os
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "original.h5")  # h5를 스크립트와 같은 폴더에 둘 때

print("MODEL_PATH =", MODEL_PATH)
print("EXISTS =", os.path.exists(MODEL_PATH))

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
model.summary()
