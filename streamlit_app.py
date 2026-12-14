"""PharmaRAG web app: ask a drug question, get a cited answer from FDA labels.

Run: streamlit run streamlit_app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from pharmarag.answer import DEFAULT_MODEL, DISCLAIMER, ask_question, load_env, make_gemini
from pharmarag.ingest import read_jsonl
from pharmarag.quota import DailyCounter, answer_key
from pharmarag.search import Searcher

CHUNKS = Path("data/chunks.jsonl")
EXAMPLES = [
    "Can acetaminophen cause liver damage?",
    "Is lisinopril safe during pregnancy?",
    "What happens if alprazolam is taken with opioids?",
    "Which drugs interact with atorvastatin?",
    "How much does a 30-day supply of atorvastatin cost?",
]

st.set_page_config(page_title="PharmaRAG", layout="centered")
load_env()  # local: reads .env


def load_cloud_secrets() -> None:
    """On Streamlit Cloud the key lives in the app's Secrets settings, not in a file in the repo."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, str):
                os.environ.setdefault(key, value)
    except FileNotFoundError:  # no secrets file locally: .env is used instead
        pass


load_cloud_secrets()
SESSION_LIMIT = int(os.environ.get("SESSION_LIMIT", "10"))  # new questions per visitor
DAILY_LIMIT = int(os.environ.get("DAILY_LIMIT", "200"))  # new questions per day, whole app


@st.cache_resource(show_spinner="Loading search models (first run only)...")
def get_searcher() -> Searcher:
    """Built once per server, not on every click: loading models takes ~20 s."""
    searcher = Searcher(read_jsonl(CHUNKS), use_dense=True)
    searcher.search("warm up", mode="rerank", k=1)  # loads the cross-encoder now
    return searcher


@st.cache_resource
def get_generator(model: str):
    return make_gemini(model)


@st.cache_resource
def shared_state() -> tuple[dict, DailyCounter]:
    """One answer cache and one daily counter shared by every visitor of this server."""
    return {}, DailyCounter(DAILY_LIMIT)


st.title("PharmaRAG")
st.caption("Answers about prescription drugs, grounded in official FDA drug labels, "
           "with a citation for every claim.")

with st.sidebar:
    st.header("Settings")
    mode = st.selectbox("Retrieval", ["rerank", "dense", "hybrid", "bm25"],
                        help="rerank = dense top 20, re-sorted by a cross-encoder (best measured)")
    k = st.slider("Label excerpts given to the model", 3, 10, 5)
    model = os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL  # fixed, so visitors can't switch quotas
    st.caption(f"Model: {model}")
    st.markdown("Measured on 50 questions: Recall@5 0.94, correct section cited in 94% "
                "of answers, 10/10 out-of-scope questions declined.")

if not CHUNKS.exists():
    st.error("No label data yet. Run `pharmarag ingest --n 500 --with-eval` first.")
    st.stop()

if "question" not in st.session_state:
    st.session_state.question = ""

st.write("Try an example:")
cols = st.columns(len(EXAMPLES))
for col, example in zip(cols, EXAMPLES):
    if col.button(example, use_container_width=True):
        st.session_state.question = example

with st.form("ask"):
    question = st.text_input("Your question", key="question",
                             placeholder="e.g. Can metformin cause stomach problems?")
    submitted = st.form_submit_button("Ask", type="primary")

if submitted and question.strip():
    cache, daily = shared_state()
    key = answer_key(question, mode, k, model)
    used = st.session_state.setdefault("used", 0)
    if key in cache:  # asked before by anyone: free, no API call
        result, top = cache[key]
    elif used >= SESSION_LIMIT:
        st.warning(f"This demo allows {SESSION_LIMIT} new questions per visit. "
                   "Try an example question, or run it locally from the GitHub repo.")
        st.stop()
    elif not daily.use():
        st.warning("The demo reached today's question limit. Example questions still work, "
                   "or run it locally from the GitHub repo.")
        st.stop()
    else:
        try:
            with st.spinner("Searching labels and writing a cited answer..."):
                result, top = ask_question(question, get_searcher(), get_generator(model), mode, k)
        except RuntimeError as e:  # e.g. missing API key
            st.error(str(e))
            st.stop()
        except Exception as e:  # noqa: BLE001 - show any API error (e.g. rate limit) in the page
            st.error(f"The model call failed: {e}")
            st.stop()
        cache[key] = (result, top)
        st.session_state.used = used + 1

    if result["found"]:
        st.markdown(result["answer"])
    else:
        st.info(result["answer"])
    for w in result["warnings"]:
        st.warning(w)

    if result["sources"]:
        st.subheader("Sources")
        for s in result["sources"]:
            chunk = top[s["n"] - 1]
            with st.expander(f"[{s['n']}] {s['drug']} · {s['section']}"):
                st.write(chunk["text"])

    with st.expander("All retrieved excerpts"):
        for i, c in enumerate(top, start=1):
            st.markdown(f"**[{i}] {c['drug']} · {c['section']}**")
            st.caption(c["text"][:400] + ("..." if len(c["text"]) > 400 else ""))

st.caption(DISCLAIMER)
