"""课程字幕问答的 Streamlit 页面。

调用项目现有的 BM25 + 向量混合检索和 Ollama/Qwen 生成逻辑；
展示回答、引用原文，以及资料不足或引用检查失败的具体原因。
运行：python -m streamlit run app.py
"""

import json
import sys
from pathlib import Path

import streamlit as st


# 从项目根目录启动时，也能导入 src 中的现有模块。
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

@st.cache_resource(show_spinner="正在加载字幕索引和 BGE-M3 模型……")
def load_resources():
    """只加载一次大模型和索引，避免每次提交问题时重复占用内存。"""
    import faiss
    from ollama import Client
    from sentence_transformers import SentenceTransformer
    from src.hybrid_retriever import DOCS_FILE, INDEX_FILE, MODEL_PATH

    with DOCS_FILE.open("r", encoding="utf-8") as file:
        docs = json.load(file)

    index = faiss.read_index(str(INDEX_FILE))
    if index.ntotal != len(docs):
        raise ValueError("索引与 docs.json 数量不一致，请重新运行 src/build_index.py")

    embedding_model = SentenceTransformer(str(MODEL_PATH), local_files_only=True)
    # 用 127.0.0.1 避免本机代理将 localhost 请求转发出去。
    client = Client(host="http://127.0.0.1:11434")
    return docs, index, embedding_model, client


def show_source(number, doc, quotes):
    """展示引用编号与原始字幕的对应关系。"""
    with st.expander(f"[{number}] {doc['course']} / {doc['video']} · {doc['start']:.1f}–{doc['end']:.1f} 秒"):
        st.write(f"章节：{doc['chapter']}")
        st.write(f"来源 ID：{doc['id']} · ccid：{doc['ccid']}")
        for excerpt in dict.fromkeys(q["text"] for q in quotes if q["source"] == number):
            st.text(f"引用片段：{excerpt}")
        st.write(doc["text"])


def show_result(item):
    """显示回答状态、引用原文及排查信息。"""
    status = item["status"]
    if status in {"answered", "related_sources"}:
        if status == "related_sources":
            st.warning(item["detail"])
            with st.expander("查看待核查原文"):
                st.text(item["answer"])
        else:
            st.markdown(item["answer"])
        if status == "answered":
            st.success(item["detail"])
        st.subheader("引用原文")
        for number in item["citations"]:
            show_source(number, item["results"][number - 1][0], item.get("quotes", []))
    elif status == "refused":
        st.info(item["detail"])
        st.write(item["answer"])
    elif status == "model_error":
        st.error(item["detail"])
    else:
        st.warning(item["detail"])
        if item["answer"]:
            with st.expander("查看未展示的模型原文（仅用于排查）"):
                st.text(item["answer"])

    if item["results"]:
        with st.expander("查看本次检索的候选字幕"):
            for number, (doc, score, sources) in enumerate(item["results"], start=1):
                ranking = f"RRF {score:.4f} · " if score is not None else ""
                st.write(
                    f"[{number}] {doc['video']} · {doc['start']:.1f}–{doc['end']:.1f} 秒 · "
                    f"{ranking}{'、'.join(sources)}"
                )
                st.caption(doc["text"])


def main():
    st.set_page_config(page_title="课程字幕问答", page_icon="📚", layout="wide")
    st.title("📚 课程字幕问答")
    st.caption("基于课程字幕的混合检索与本地 Qwen 回答；引用编号对应下方原文。")

    if "history" not in st.session_state:
        st.session_state.history = []

    with st.form("question_form", clear_on_submit=True):
        question = st.text_input("请输入课程问题", placeholder="例如：邻接矩阵是什么？")
        submitted = st.form_submit_button("提问")

    if submitted:
        question = question.strip()
        if not question:
            st.warning("请输入问题。")
        else:
            try:
                with st.spinner("正在检索字幕并生成回答……"):
                    from src.generator import ask_question

                    resources = load_resources()
                    result = ask_question(question, *resources)
                st.session_state.history.append({"question": question, "result": result})
            except Exception as exc:
                st.error(f"初始化或检索失败：{exc}")

    for turn in reversed(st.session_state.history):
        st.divider()
        st.markdown(f"**问题：** {turn['question']}")
        show_result(turn["result"])

    if st.session_state.history and st.button("清空页面记录"):
        st.session_state.history = []
        st.rerun()


if __name__ == "__main__":
    main()
