"""查看评估题及其对应的原始字幕，供人工核对标准答案。

运行示例：python src/review_questions.py Q12
不提供题号时，依次打印全部 30 道题。
"""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_FILE = ROOT / "data/evaluation/questions.jsonl"
DOCS_FILE = ROOT / "data/docs.json"


def main():
    parser = argparse.ArgumentParser(description="核对评估题的原始字幕")
    parser.add_argument("question_id", nargs="?", help="题号，例如 Q12")
    args = parser.parse_args()

    # 字幕块 ID 是人工标注的依据；先检查它是否仍在当前资料中。
    with DOCS_FILE.open("r", encoding="utf-8") as file:
        docs = {doc["id"]: doc for doc in json.load(file)}
    with QUESTIONS_FILE.open("r", encoding="utf-8") as file:
        questions = [json.loads(line) for line in file if line.strip()]

    if args.question_id:
        questions = [q for q in questions if q["id"] == args.question_id.upper()]
        if not questions:
            parser.error("没有找到该题号")

    for q in questions:
        print(f"\n{q['id']}  问题：{q['question']}")
        print(f"预期：{'可回答' if q['answerable'] else '应拒答'}")
        print(f"参考答案：{q['reference_answer']}")
        for evidence_id in q["evidence_ids"]:
            doc = docs.get(evidence_id)
            if doc is None:
                print(f"[证据 ID 不存在] {evidence_id}")
                continue
            print(
                f"证据：{doc['id']} · {doc['video']} · "
                f"{doc['start']:.1f}–{doc['end']:.1f} 秒"
            )
            print(f"原始字幕：{doc['text']}")


if __name__ == "__main__":
    main()
