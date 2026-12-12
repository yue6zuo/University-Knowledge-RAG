"""BM25 字幕检索脚本。

作用：读取 chunks.jsonl，对字幕文本分词并建立 BM25 索引；输入问题后，
按相关性列出文本块、得分、课程视频及原始时间位置。
运行方式：python src/bm25_retriever.py "栈的定义" --top-k 5
"""

import argparse
import json
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHUNKS = PROJECT_ROOT / "data/processed/chunks.jsonl"
STOP_WORDS = {"什么", "是", "的", "吗", "呢", "怎么", "如何", "请问", "一个", "我们"}


def tokenize(text: str):
    """使用 jieba 分词，并去除空白和常见问句词。"""
    return [word.strip().lower() for word in jieba.cut(text)
            if word.strip() and word.strip().lower() not in STOP_WORDS]


def load_chunks(path: Path):
    """从 JSONL 文件读取已分好的字幕块。"""
    with path.open("r", encoding="utf-8-sig") as source:
        return [json.loads(line) for line in source if line.strip()]


def search(query: str, chunks: list[dict], top_k: int = 5):
    """为每个文本块计算 BM25 得分，返回得分最高的非零结果。"""
    if not query.strip() or not chunks:
        return []
    # 先对所有字幕块分词，再将用户问题按相同方式分词。
    corpus = [tokenize(chunk["text"]) for chunk in chunks]
    bm25 = BM25Okapi(corpus)
    query_tokens = tokenize(query)
    if not query_tokens:
        return []
    scores = bm25.get_scores(query_tokens)
    ranked = sorted(range(len(chunks)), key=lambda index: scores[index], reverse=True)
    return [(chunks[index], float(scores[index])) for index in ranked[:top_k]
            if scores[index] > 0]


if __name__ == "__main__":
    # 终端入口：接收查询语句，输出前 top_k 条结果和可核查的来源。
    parser = argparse.ArgumentParser(description="在课程字幕块中进行 BM25 检索")
    parser.add_argument("query", help="要检索的问题或关键词")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)
    results = search(args.query, chunks, args.top_k)
    if not results:
        print("没有找到匹配的课程字幕。")
    for rank, (chunk, score) in enumerate(results, 1):
        print(f"\n[{rank}] BM25={score:.3f}  {chunk['course']} / {chunk['video']}")
        print(f"章节：{chunk['chapter']}  视频位置：{chunk['start']:.1f}–{chunk['end']:.1f} 秒")
        print(f"来源：{chunk['id']}  ccid={chunk['ccid']}")
        print(chunk["text"])
