import os
import glob
import json
import numpy as np
from .preprocessing import load_and_preprocess
from .embedder import get_embedding


def build_index_from_many_exp(runs_detect_dir: str, out_dir: str = "embedding_store"):
    pattern = os.path.join(runs_detect_dir, "exp*", "crops", "dog_nose", "*")
    all_paths = []
    for p in glob.glob(pattern):
        if os.path.isfile(p) and p.lower().endswith((".jpg", ".jpeg", ".png")):
            all_paths.append(p)

    if not all_paths:
        raise RuntimeError(f"No images found with pattern: {pattern}")

    vectors, meta = [], []
    for p in all_paths:
        img = load_and_preprocess(p)
        vec = get_embedding(img)
        vectors.append(vec)
        meta.append({"path": p})

    vectors = np.asarray(vectors, dtype=np.float32)
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "embeddings.npy"), vectors)
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[OK] indexed {len(all_paths)} images from exp*")
    print(f"[OK] saved: {out_dir}/embeddings.npy, {out_dir}/meta.json")

if __name__ == "__main__":
    RUNS_DETECT = r"C:\Users\ghks3\IdeaProjects\dognose_recognition_management_service\crop_dognose_yoloV5\runs\detect"
    build_index_from_many_exp(RUNS_DETECT, out_dir="embedding_store")
