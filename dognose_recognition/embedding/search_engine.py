import json
import numpy as np

def search_topk(query_vec: np.ndarray, k: int = 5, store_dir: str = "embedding_store"):
    db_vecs = np.load(f"{store_dir}/embeddings.npy")  # (N,D)
    with open(f"{store_dir}/meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    scores = db_vecs @ query_vec  # cosine (L2 normalize 되어있다는 가정)
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k-1)[:k]
    idx = idx[np.argsort(-scores[idx])]

    results = []
    for i in idx:
        results.append({
            "score": float(scores[i]),
            "path": meta[i]["path"],
        })
    return results
