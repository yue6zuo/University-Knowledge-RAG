"""混合检索脚本。

同时运行 BM25 和 FAISS 向量检索，使用 RRF 融合两组排名。
输入问题后显示前 5 个字幕块及其来源。
运行：python src/hybrid_retriever.py
"""

import json
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from bm25_retriever import search as bm25_search


ROOT = Path(__file__).resolve().parents[1]
INDEX_FILE = ROOT / "data/faiss.index"
DOCS_FILE = ROOT / "data/docs.json"
MODEL_PATH = ROOT / "models/bge-m3"


def hybrid_search(query, docs, index, model, candidate_count=20, top_k=5):
    """分别召回候选字幕，再按 RRF 得分合并。"""

    # BM25 返回 (字幕块, BM25 得分)；融合时使用排名而非原始得分。
    bm25_results = bm25_search(query, docs, top_k=candidate_count)

    # 向量检索使用建索引时保存的同一份 docs 顺序。
    query_vector = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    query_vector = np.asarray(query_vector, dtype="float32")
    _, vector_ids = index.search(query_vector, candidate_count)

    rrf_scores = defaultdict(float)
    sources = defaultdict(list)

    for rank, (doc, _) in enumerate(bm25_results, start=1):
        doc_id = doc["id"]
        rrf_scores[doc_id] += 1 / (60 + rank)
        sources[doc_id].append(f"BM25 第 {rank} 名")

    for rank, position in enumerate(vector_ids[0], start=1):
        if position < 0:
            continue
        doc_id = docs[int(position)]["id"]
        rrf_scores[doc_id] += 1 / (60 + rank)
        sources[doc_id].append(f"向量第 {rank} 名")

    docs_by_id = {doc["id"]: doc for doc in docs}
    ranked_ids = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True,
    )[:top_k]

    return [
        (docs_by_id[doc_id], rrf_scores[doc_id], sources[doc_id])
        for doc_id in ranked_ids
    ]


def main():
    with DOCS_FILE.open("r", encoding="utf-8") as f:
        docs = json.load(f)

    index = faiss.read_index(str(INDEX_FILE))
    if index.ntotal != len(docs):
        raise ValueError("索引与 docs.json 数量不一致，请重新建立索引")

    print("正在加载 BGE-M3……")
    model = SentenceTransformer(str(MODEL_PATH), local_files_only=True)
    print("加载完成。输入问题；输入 q 退出。")

    while True:
        query = input("\n问题：").strip()
        if query.lower() == "q":
            break
        if not query:
            continue

        results = hybrid_search(query, docs, index, model)
        for rank, (doc, score, sources) in enumerate(results, start=1):
            print(f"\n[{rank}] RRF={score:.4f}；来源排名：{'、'.join(sources)}")
            print(f"课程：{doc['course']}；视频：{doc['video']}")
            print(
                f"章节：{doc['chapter']}；"
                f"时间：{doc['start']:.1f}–{doc['end']:.1f} 秒"
            )
            print(f"来源 ID：{doc['id']}")
            print(f"字幕：{doc['text']}")


if __name__ == "__main__":
    main()