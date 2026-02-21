import json
import numpy as np

from dognose_recognition.embedding.embedder import get_embedding
from dognose_recognition.embedding.preprocessing import load_and_preprocess
from dognose_recognition.embedding.search_engine import search_topk


QUERY_IMG = r"C:\Users\ghks3\IdeaProjects\dognose_recognition_management_service\crop_dognose_yoloV5\runs\detect\exp7\crops\dog_nose\dog2_a.jpg"
# ↑ 파일명이 정확히 뭐였는지에 맞게 바꿔줘 (탐색기에서 실제 파일명 확인)

img = load_and_preprocess(QUERY_IMG)
qvec = get_embedding(img)

results = search_topk(qvec, k=5, store_dir="embedding_store")

print("=== Top-K ===")
for r in results:
    print(f"score={r['score']:.6f} | path={r['path']}")
