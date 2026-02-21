import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

print("[1] TF version:", tf.__version__)

MODEL_PATH = r"dognose_recognition\model\original.h5"
IMG1_PATH = r"crop_dognose_yoloV5/runs/detect/exp5/crops/dog_nose/dog1_a.jpg"
IMG2_PATH = r"crop_dognose_yoloV5/runs/detect/exp7/crops/dog_nose/dog2_a.jpg"
IMG_SIZE = (224, 224)

def load_preprocess(img_path: str) -> np.ndarray:
    print(f"[X] loading img: {img_path}")
    
    # grayscale로 로드
    img = image.load_img(img_path, target_size=(96, 96), color_mode="grayscale")
    
    x = image.img_to_array(img).astype(np.float32) / 255.0
    
    # shape: (96,96,1)
    x = np.expand_dims(x, axis=0)  # (1,96,96,1)
    
    return x


print("[2] loading model...")
model = load_model(MODEL_PATH, compile=False)
print("[3] model loaded")

# (선택) 모델이 정말 2-input인지 확인용
try:
    print("[3-1] model inputs:", len(model.inputs))
    for i, inp in enumerate(model.inputs):
        print(f"  - input[{i}] shape:", inp.shape)
    print("[3-2] model output shape:", model.output_shape)
except Exception as e:
    print("[3-?] model shape print failed:", e)

x1 = load_preprocess(IMG1_PATH)
x2 = load_preprocess(IMG2_PATH)

print("[4] predicting (pair)...")
# 2-input siamese 모델이므로 [x1, x2]로 넣는다
pred = model.predict([x1, x2], verbose=0)

# pred 형태가 (1, 1) / (1,) / (1, n) 등 다양할 수 있어서 안전하게 스칼라로 변환
score = float(np.ravel(pred)[0])
print("[5] score:", score)
