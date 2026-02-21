import cv2
import numpy as np

def load_and_preprocess(img_path: str) -> np.ndarray:
    """
    return: (96, 96, 1) float32, 값 범위 0~1
    """
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")

    img = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=-1)  # (96,96,1)
    return img
