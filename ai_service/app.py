import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

from .yolo_cropper import crop_dognose
from .matcher import match_crop_image
from .config import YOLO_DIR

app = FastAPI()

UPLOAD_DIR = YOLO_DIR / "runs" / "detect" / "_api_tmp" / "_uploads"


@app.post("/match")
async def match(file: UploadFile = File(...), k: int = 5):
    if not file.filename:
        raise HTTPException(status_code=400, detail="filename missing")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    input_path = UPLOAD_DIR / f"{uuid.uuid4().hex}_{file.filename}"

    with open(input_path, "wb") as f:
        f.write(await file.read())

    try:
        # 1️⃣ YOLO 크롭
        crop_path = crop_dognose(str(input_path))

        # 2️⃣ Siamese 검색
        results = match_crop_image(crop_path, k=k)

        return JSONResponse({
            "query": file.filename,
            "crop_path": crop_path,
            "topk": results
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
