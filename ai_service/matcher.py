from dognose_recognition.embedding.preprocessing import load_and_preprocess
from dognose_recognition.embedding.embedder import get_embedding
from dognose_recognition.embedding.search_engine import search_topk

from .config import STORE_DIR


def match_crop_image(crop_path: str, k: int = 5):
    img = load_and_preprocess(crop_path)
    qvec = get_embedding(img)

    results = search_topk(qvec, k=k, store_dir=str(STORE_DIR))

    return results
