from pathlib import Path

# ===== 프로젝트 루트 기준 경로 =====
PROJECT_ROOT = Path(__file__).resolve().parents[1]

YOLO_DIR = PROJECT_ROOT / "crop_dognose_yoloV5"
YOLO_WEIGHTS = YOLO_DIR / "runs/train/dog_nose_yolov5n_14/weights/best.pt"

STORE_DIR = PROJECT_ROOT / "embedding_store"

# YOLO 실행 설정
YOLO_IMG_SIZE = (640, 640)
YOLO_CONF = 0.25
