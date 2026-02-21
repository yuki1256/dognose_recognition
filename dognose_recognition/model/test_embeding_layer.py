import tensorflow as tf

model = tf.keras.models.load_model("original.h5", compile=False)
model.summary()

# 레이어 이름 쭉 보기
for i, layer in enumerate(model.layers):
    print(i, layer.name, layer.output_shape if hasattr(layer, "output_shape") else "")
