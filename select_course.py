# 按课程章节顺序选取、使用课程目录中的视频标题

import json
from pathlib import Path

ROOT = Path(__file__).parent
COURSE_ID = "C_696773"
LIMIT = 57

course_file = ROOT / "data/raw/entities/course.json"
video_file = ROOT / "data/raw/entities/video.json"
mapping_file = ROOT / "data/raw/relations/video_id-ccid.txt"
output_file = ROOT / "data/processed/selected_videos.jsonl"

# 官方数据为每行一个 JSON 对象，逐行读取以免一次加载大文件。
def read_json_lines(path):
    with path.open("r", encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path} 第 {line_number} 行不是有效 JSON") from e

# 1. 找到指定课程
course = next(
    (item for item in read_json_lines(course_file)
     if item.get("id") == COURSE_ID),
    None,
)
if course is None:
    raise SystemExit(f"找不到课程 {COURSE_ID}，请检查 course.json")

print("课程：", course.get("name"))
print("课程 ID：", course.get("id"))

# 2. 取得该课程下的视频资源 ID 及章节标题
resources = {}
for order, item in enumerate(course.get("resource", [])):
    resource_id = item.get("resource_id", "")
    if resource_id.startswith("V_"):
        resources[resource_id] = {**item, "_order": order}

print("课程中的视频资源数：", len(resources))

# 3. 通过对应表，把 video_id 转成 ccid
ccid_to_resource = {}
with mapping_file.open("r", encoding="utf-8-sig") as f:
    for line in f:
        parts = line.strip().split("\t")
        if len(parts) != 2:
            continue
        video_id, ccid = parts
        if video_id in resources:
            ccid_to_resource.setdefault(ccid, resources[video_id])

print("匹配到的不同 ccid 数：", len(ccid_to_resource))

# 4. 在视频文件中寻找有字幕的视频
selected = []
for video in read_json_lines(video_file):
    ccid = str(video.get("ccid", ""))
    if ccid not in ccid_to_resource:
        continue

    subtitles = video.get("text")
    if not isinstance(subtitles, list):
        continue

    readable = [s.strip() for s in subtitles if isinstance(s, str) and s.strip()]
    if not readable:
        continue

    resource = ccid_to_resource[ccid]
    titles = resource.get("titles") or []
    specific_title = next((title for title in reversed(titles)
                           if isinstance(title, str) and title.strip()
                           and title.strip().lower() != "video"), None)
    selected.append({
        "course_id": COURSE_ID,
        "course_name": course.get("name"),
        "ccid": ccid,
        "video_name": specific_title or video.get("name"),
        "chapter": resource.get("chapter"),
        "titles": titles,
        "start": video.get("start"),
        "end": video.get("end"),
        "text": subtitles,
        "_order": resource["_order"],
    })

selected.sort(key=lambda item: item["_order"])
selected = selected[:LIMIT]
for item in selected:
    del item["_order"]

output_file.parent.mkdir(parents=True, exist_ok=True)
with output_file.open("w", encoding="utf-8") as f:
    for item in selected:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print("有字幕的视频数：", len(selected))
print("保存到：", output_file)

for item in selected[:3]:
    print("\n视频：", item["video_name"])
    print("章节标题：", item["titles"])
    print("字幕示例：", " ".join(
        s for s in item["text"][:5] if isinstance(s, str)
    )[:200])
