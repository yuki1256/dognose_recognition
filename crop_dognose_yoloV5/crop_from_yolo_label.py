import os
import cv2

# 입력/출력 경로
IMG_PATH = r"runs\detect\exp3\test.png"
LABEL_PATH = r"runs\detect\exp3\labels\test.txt"
OUT_DIR = r"runs\detect\exp3\crops_manual"
os.makedirs(OUT_DIR, exist_ok=True)

img = cv2.imread(IMG_PATH)
if img is None:
    raise RuntimeError(f"이미지 못 읽음: {IMG_PATH}")

h, w = img.shape[:2]

with open(LABEL_PATH, "r", encoding="utf-8") as f:
    lines = [line.strip() for line in f.readlines() if line.strip()]

if not lines:
    raise RuntimeError("라벨 파일에 박스가 없음(탐지 0개)")

# YOLO 라벨 포맷: class x_center y_center width height
# (save-conf를 켰다면 뒤에 conf가 더 붙을 수 있음)
parts = lines[0].split()
xc, yc, bw, bh = map(float, parts[1:5])

x1 = int((xc - bw / 2) * w)
y1 = int((yc - bh / 2) * h)
x2 = int((xc + bw / 2) * w)
y2 = int((yc + bh / 2) * h)

# 경계 보정
x1 = max(0, min(w - 1, x1))
y1 = max(0, min(h - 1, y1))
x2 = max(0, min(w, x2))
y2 = max(0, min(h, y2))

crop = img[y1:y2, x1:x2]
out_path = os.path.join(OUT_DIR, "nose_crop.png")
cv2.imwrite(out_path, crop)

print("saved:", out_path)
print("bbox:", x1, y1, x2, y2)
