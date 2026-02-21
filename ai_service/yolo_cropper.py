import sys
import uuid
from pathlib import Path

from .config import YOLO_DIR, YOLO_WEIGHTS, YOLO_IMG_SIZE, YOLO_CONF

# YOLOv5 폴더를 import 가능하게 추가
if str(YOLO_DIR) not in sys.path:
    sys.path.append(str(YOLO_DIR))

from detect import run  # YOLOv5 detect.py의 run()


def crop_dognose(source_img_path: str) -> str:
    """
    원본 이미지 -> YOLO -> 코 crop 이미지 경로 반환
    """
    req_name = f"req_{uuid.uuid4().hex}"
    project_dir = YOLO_DIR / "runs" / "detect" / "_api_tmp"

    run(
        weights=str(YOLO_WEIGHTS),
        source=source_img_path,
        imgsz=YOLO_IMG_SIZE,
        conf_thres=YOLO_CONF,
        save_crop=True,
        exist_ok=True,
        project=str(project_dir),
        name=req_name,
        nosave=True,
        save_txt=False
    )

    crops_dir = project_dir / req_name / "crops" / "dog_nose"
    if not crops_dir.exists():
        raise RuntimeError(f"No crop folder found: {crops_dir}")

    images = sorted([p for p in crops_dir.iterdir() if p.suffix.lower() in [".jpg", ".png", ".jpeg"]])
    if not images:
        raise RuntimeError("No cropped image generated")

    return str(images[0])
