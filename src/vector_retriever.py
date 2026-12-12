"""使用 FAISS 检索课程字幕。

加载已建立的索引和 BGE-M3；输入问题后，显示最相近的字幕、
课程、章节、视频时间及来源 ID。按q退出
运行：python src/vector_retriever.py
"""

import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]
INDEX_FILE = ROOT / "data/faiss.index"
DOCS_FILE = ROOT / "data/docs.json"
MODEL_PATH = ROOT / "models/bge-m3"

def main():
    index = faiss.read_index(str(INDEX_FILE))

    with DOCS_FILE.open("r", encoding="utf-8") as f:
        docs = json.load(f)

    if index.ntotal != len(docs):
        raise ValueError("索引条数与资料条数不一致，请重新运行 build_index.py")

    print("正在加载 BGE-M3……")
    model = SentenceTransformer(str(MODEL_PATH), local_files_only=True)
    print("加载完成。输入问题开始检索；输入 q 退出。")

    while True:
        query = input("\n问题：").strip()
        if query.lower() == "q":
            break
        if not query:
            continue

        query_vector = model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        query_vector = np.asarray(query_vector, dtype="float32")

        scores, ids = index.search(query_vector, 5)

        for rank, (doc_id, score) in enumerate(zip(ids[0], scores[0]), 1):
            if doc_id < 0:
                continue
            doc = docs[int(doc_id)]
            print(f"\n[{rank}] 相似度：{score:.3f}")
            print(f"课程：{doc['course']}；视频：{doc['video']}")
            print(f"章节：{doc['chapter']}；时间：{doc['start']:.1f}–{doc['end']:.1f} 秒")
            print(f"来源 ID：{doc['id']}")
            print(f"字幕：{doc['text']}")


if __name__ == "__main__":
    main()