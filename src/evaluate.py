"""批量评估课程字幕问答系统。

读取 data/evaluation/questions.jsonl，逐题运行与网页相同的检索和生成逻辑；
保存每题的检索字幕、模型回答、引用状态，并统计检索命中与拒答情况。
运行示例：python src/evaluate.py --ids Q12 Q21
完整评估：python src/evaluate.py
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import faiss
from ollama import Client
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from generator import ask_question  # noqa: E402
from hybrid_retriever import DOCS_FILE, INDEX_FILE, MODEL_PATH  # noqa: E402


QUESTIONS_FILE = ROOT / "data/evaluation/questions.jsonl"
DEFAULT_OUTPUT = ROOT / "data/evaluation/results.jsonl"


def load_questions(selected_ids):
    """读入题目；指定题号时只运行这些题。"""
    with QUESTIONS_FILE.open("r", encoding="utf-8") as file:
        questions = [json.loads(line) for line in file if line.strip()]

    if selected_ids:
        selected_ids = {value.upper() for value in selected_ids}
        found_ids = {item["id"] for item in questions}
        unknown = selected_ids - found_ids
        if unknown:
            raise ValueError(f"题号不存在：{', '.join(sorted(unknown))}")
        questions = [item for item in questions if item["id"] in selected_ids]
    return questions


def load_resources():
    """加载与网页问答相同的字幕、FAISS 索引和本地模型。"""
    with DOCS_FILE.open("r", encoding="utf-8") as file:
        docs = json.load(file)
    index = faiss.read_index(str(INDEX_FILE))
    if index.ntotal != len(docs):
        raise ValueError("索引与 docs.json 数量不一致，请重新建立索引")
    model = SentenceTransformer(str(MODEL_PATH), local_files_only=True)
    client = Client(host="http://127.0.0.1:11434")
    return docs, index, model, client


def evaluate_one(question, resources):
    """运行一道题并记录可自动核验的结果。"""
    try:
        result = ask_question(question["question"], *resources)
    except Exception as exc:
        result = {
            "status": "pipeline_error",
            "answer": "",
            "results": [],
            "citations": [],
            "detail": str(exc),
        }

    retrieved = []
    for doc, score, sources in result["results"]:
        retrieved.append(
            {
                "id": doc["id"],
                "parent_id": doc.get("parent_id"),
                "course": doc["course"],
                "video": doc["video"],
                "start": doc["start"],
                "end": doc["end"],
                "text": doc["text"],
                "rrf_score": score,
                "retrieval_sources": sources,
            }
        )

    retrieved_ids = {item["parent_id"] or item["id"] for item in retrieved[:5]}
    evidence_pool_ids = {item["parent_id"] or item["id"] for item in retrieved}
    cited_ids = [retrieved[number - 1]["id"] for number in result["citations"]
                 if 1 <= number <= len(retrieved)]
    gold_ids = set(question["evidence_ids"])
    cited_parent_ids = {item["parent_id"] or item["id"] for item in retrieved
                        if item["id"] in cited_ids}

    return {
        "id": question["id"],
        "question": question["question"],
        "answerable": question["answerable"],
        "reference_answer": question["reference_answer"],
        "evidence_ids": question["evidence_ids"],
        "status": result["status"],
        "detail": result["detail"],
        "model_answer": result["answer"],
        "citation_numbers": result["citations"],
        "cited_ids": cited_ids,
        "retrieved": retrieved,
        "quotes": result.get("quotes", []),
        "generation_failure": result.get("generation_failure"),
        "fallback_reason": result.get("fallback_reason"),
        "evidence_pool_hit": bool(gold_ids & evidence_pool_ids) if question["answerable"] else None,
        "retrieval_hit_at_5": bool(gold_ids & retrieved_ids) if question["answerable"] else None,
        "cited_gold_evidence": bool(gold_ids & cited_parent_ids) if question["answerable"] else None,
        "explicit_refusal_correct": result["status"] == "refused" if not question["answerable"] else None,
        # 语义正确性与“引用是否支持结论”需要人工核对，不由编号匹配代替。
        "manual_answer_correct": None,
        "manual_citation_supported": None,
    }


def make_summary(records):
    """统计自动指标；人工指标留待核对后填写。"""
    positives = [item for item in records if item["answerable"]]
    negatives = [item for item in records if not item["answerable"]]
    return {
        "total": len(records),
        "answerable": len(positives),
        "should_refuse": len(negatives),
        "retrieval_hit_at_5": sum(bool(item["retrieval_hit_at_5"]) for item in positives),
        "evidence_pool_hit": sum(bool(item["evidence_pool_hit"]) for item in positives),
        "cited_gold_evidence": sum(bool(item["cited_gold_evidence"]) for item in positives),
        "explicit_refusal_correct": sum(bool(item["explicit_refusal_correct"]) for item in negatives),
        "status_counts": dict(Counter(item["status"] for item in records)),
        "related_sources": sum(item["status"] == "related_sources" for item in records),
        "note": "按重排后的证据计算命中。拆分片段按父块匹配旧标注，仍需核对实际原文。",
    }


def main():
    parser = argparse.ArgumentParser(description="批量评估课程问答系统")
    parser.add_argument("--ids", nargs="+", help="只运行指定题号，例如 Q12 Q21")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="逐题结果的 JSONL 路径")
    args = parser.parse_args()

    questions = load_questions(args.ids)
    print(f"准备运行 {len(questions)} 题，正在加载模型……", flush=True)
    resources = load_resources()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = []

    # 每完成一题就写入文件；中途停止时，已有结果仍可查看。
    with args.output.open("w", encoding="utf-8") as file:
        for index, question in enumerate(questions, start=1):
            record = evaluate_one(question, resources)
            records.append(record)
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            print(f"[{index}/{len(questions)}] {question['id']} {record['status']}", flush=True)

    summary = make_summary(records)
    summary_file = args.output.with_name(args.output.stem + "_summary.json")
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"逐题结果：{args.output}")
    print(f"汇总结果：{summary_file}")


if __name__ == "__main__":
    main()
