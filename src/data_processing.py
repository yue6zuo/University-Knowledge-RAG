"""字幕分块脚本。

作用：读取 selected_videos.jsonl，把每个视频的逐句字幕合并成 5～10 句的文本块，
并保留课程、章节、视频、原始句子位置及起止时间，输出 chunks.jsonl。
运行：python src/data_processing.py
"""

import argparse
import json
import math
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data/processed/selected_videos.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/processed/chunks.jsonl"

# 识别讲者明确转向另一概念的提示。句内切换没有独立时间戳，保留原句。
TOPIC_SHIFT = re.compile(
    r"^(?:其中一种.{0,18}(?:是指|是说)|另(?:外)?一种.{0,18}(?:是指|是说|是)|"
    r"下[面边](?:我们|我)?(?:再|接着|来|要|将|就)*"
    r"(?:看一下|介绍|讨论|讲解))"
)


def split_evidence(doc, video):
    """在原始字幕行边界拆分检索候选，保留原索引块的来源。"""
    start, stop = doc["sentence_start"], doc["sentence_end"] + 1
    rows = video["text"]
    cuts = [start] + [
        i for i in range(start + 1, stop)
        if isinstance(rows[i], str) and TOPIC_SHIFT.match(rows[i].strip())
    ] + [stop]
    if len(cuts) == 2:
        return [doc]
    pieces = []
    for left, right in zip(cuts, cuts[1:]):
        indexes = [i for i in range(left, right) if isinstance(rows[i], str) and rows[i].strip()]
        if not indexes:
            continue
        first, last = indexes[0], indexes[-1]
        # 定义有时跨旧块，下一行才报出名称。仅用它作为排序提示。
        next_row = rows[right] if right < len(rows) else ""
        topic_hint = (
            next_row.strip()
            if left != start and isinstance(next_row, str)
            and re.match(r"^(?:我们)?(?:把它)?(?:就)?(?:称为|叫做)", next_row.strip())
            else ""
        )
        pieces.append(dict(
            doc, id=f"{doc['id']}_s{first}-{last}", parent_id=doc["id"],
            sentence_start=first, sentence_end=last,
            start=video["start"][first], end=video["end"][last],
            text=" ".join(rows[i].strip() for i in indexes),
            topic_hint=topic_hint,
        ))
    return pieces


def make_chunks(video: dict, sentences_per_chunk: int):
    """将一个视频的字幕转换为若干可追溯来源的文本块。"""
    subtitles = video["text"]
    starts = video["start"]
    ends = video["end"]
    if not (len(subtitles) == len(starts) == len(ends)):
        raise ValueError(f"字幕与时间戳数量不一致：{video.get('ccid')}")

    # 逐句对齐字幕和时间戳；空字幕跳过，但保留原始句子序号。
    valid_sentences = []
    for index, (subtitle, start, end) in enumerate(zip(subtitles, starts, ends)):
        if not isinstance(subtitle, str) or not subtitle.strip():
            continue
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            raise ValueError(f"时间戳不是数字：{video.get('ccid')} 第 {index} 句")
        if start > end:
            raise ValueError(f"起始时间晚于结束时间：{video.get('ccid')} 第 {index} 句")
        valid_sentences.append((index, subtitle.strip(), start, end))

    if not valid_sentences:
        return
    # 均匀分配句子，避免固定每 8 句切分后留下只有 1～4 句的末尾块。
    count = len(valid_sentences)
    group_count = max(math.ceil(count / 10), min(round(count / sentences_per_chunk), count // 5 or 1))
    base_size, extra = divmod(count, group_count)
    offset = 0
    for chunk_number in range(group_count):
        size = base_size + (1 if chunk_number < extra else 0)
        group = valid_sentences[offset:offset + size]
        # sentence_start/end 记录原始字幕数组下标，便于核对引用内容。
        yield {
            "id": f"{video['ccid']}_chunk_{chunk_number + 1:03d}",
            "course_id": video["course_id"],
            "course": video["course_name"],
            "chapter": video["chapter"],
            "titles": video["titles"],
            "video": video["video_name"],
            "ccid": video["ccid"],
            "start": group[0][2],
            "end": group[-1][3],
            "sentence_start": group[0][0],
            "sentence_end": group[-1][0],
            "text": " ".join(sentence[1] for sentence in group),
        }
        offset += size


def build_chunks(input_path: Path, output_path: Path, sentences_per_chunk: int):
    """逐行读取已选视频，写出 JSONL 文本块并返回视频数、文本块数。"""
    if not 5 <= sentences_per_chunk <= 10:
        raise ValueError("每块句数应在 5 到 10 之间")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    video_count = chunk_count = 0
    with input_path.open("r", encoding="utf-8-sig") as source, output_path.open(
        "w", encoding="utf-8"
    ) as destination:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                video = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"输入文件第 {line_number} 行不是有效 JSON") from exc
            video_count += 1
            for chunk in make_chunks(video, sentences_per_chunk):
                destination.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                chunk_count += 1
    return video_count, chunk_count


if __name__ == "__main__":
    # 可通过命令行更换输入、输出路径及目标句数；默认每块约 8 句。
    parser = argparse.ArgumentParser(description="将课程视频字幕按句分块")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sentences-per-chunk", type=int, default=8)
    args = parser.parse_args()
    videos, chunks = build_chunks(args.input, args.output, args.sentences_per_chunk)
    print(f"处理视频：{videos} 个；生成文本块：{chunks} 个")
    print(f"输出文件：{args.output}")
