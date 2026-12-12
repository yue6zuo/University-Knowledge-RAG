"""建立课程字幕向量索引。

读取 data/processed/chunks.jsonl，用 BGE-M3 生成向量，
保存 FAISS 索引和与向量顺序对应的字幕资料。
运行：python src/build_index.py
"""

import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]
CHUNKS_FILE = ROOT / "data/processed/chunks.jsonl"
INDEX_FILE = ROOT / "data/faiss.index"
DOCS_FILE = ROOT / "data/docs.json"
MODEL_PATH = ROOT / "models/bge-m3"



def main():
    # 读取字幕块；列表顺序必须与加入 FAISS 的向量顺序一致。
    with CHUNKS_FILE.open("r", encoding="utf-8") as f:
        docs = [json.loads(line) for line in f if line.strip()]

    if not docs:
        raise ValueError("chunks.jsonl 为空，请先运行 data_processing.py")

    texts = [doc["text"] for doc in docs]
    print(f"读取到 {len(texts)} 个字幕块，正在加载 BGE-M3……")

    model = SentenceTransformer(str(MODEL_PATH), local_files_only=True)

    # 归一化后，FAISS 的内积得分可用于比较向量相似度。
    vectors = model.encode(
        texts,
        batch_size=8,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    vectors = np.asarray(vectors, dtype="float32")

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_FILE))

    with DOCS_FILE.open("w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False)

    print(f"建索引完成：{index.ntotal} 条，向量维度 {vectors.shape[1]}")
    print(f"索引：{INDEX_FILE}")
    print(f"资料：{DOCS_FILE}")


if __name__ == "__main__":
    main()