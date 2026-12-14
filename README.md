# PharmaRAG

Ask plain-English questions about prescription drugs and get answers grounded in official FDA drug labels, with citations.

![CI](https://github.com/Hetvi6122/Pharma_RAG/actions/workflows/ci.yml/badge.svg)

**Live demo:** [pharmarag.streamlit.app](https://pharmarag.streamlit.app/) (free hosting: the first question after a quiet period takes about a minute while the models load)

![PharmaRAG demo: a question about lisinopril in pregnancy answered with cited FDA label sections](docs/demo.gif)

> **Status: retrieval with reranking, cited answers, both evaluations and a Streamlit app done.** The agent comes next.

## Problem
Drug labels are long, dense documents. Keyword search misses paraphrases ("heart attack" vs "myocardial infarction") and pure semantic search can miss exact drug names. This project combines both and keeps every result tied to a drug and label section so answers can cite their source.

## Results
### Retrieval (50 questions, 25 prescription drugs, 8,491 label chunks)
| Approach | Recall@5 | MRR@5 |
|---|---|---|
| BM25 (from scratch) | 0.700 | 0.585 |
| Dense (MiniLM) | 0.840 | 0.736 |
| Hybrid (RRF, equal weights) | 0.780 | 0.720 |
| **Dense + cross-encoder rerank** | **0.940** | **0.881** |
| Hybrid + cross-encoder rerank | 0.920 | 0.872 |

A hit means a chunk from the right drug and the right label section appears in the top 5. Reproduce with `pharmarag ingest --n 500 --with-eval && pharmarag eval --k 5 --modes bm25 dense hybrid rerank hybrid-rerank`.

**Findings:** reranking the dense top 20 with a cross-encoder (ms-marco-MiniLM-L-6-v2) raised Recall@5 by 10 points and MRR by 0.145. Adding BM25 candidates did not help, with or without reranking: keyword matches added distractors more often than correct sections.

### Answer quality (`pharmarag ask`, gemini-3.5-flash-lite, top 5 chunks)
| Metric | Dense | **Rerank** |
|---|---|---|
| Answered (of 50 answerable questions) | 0.820 | **0.980** |
| Answers with valid citations | 1.000 | 1.000 |
| Answer cites the right drug + label section | 0.760 | **0.940** |
| ...when retrieval found the right section | 0.905 | **1.000** |
| Citation precision | 0.878 | **0.931** |
| Declined unanswerable questions (n=10) | 1.000 | 1.000 |

Better retrieval carried straight through to the answers: with reranking, every question whose right section was retrieved got an answer citing it, and the model still declined all 10 questions the labels cannot answer (price, insurance, manufacturer). Reproduce with `pharmarag answer-eval --model gemini-3.5-flash-lite --mode rerank`.

## Architecture
```
openFDA label API -> section-aware chunking (200 words, 40 overlap) -> MiniLM dense search (top 20) -> cross-encoder rerank (top 5) -> Gemini answer with numbered citations -> citation check -> answer + sources
```

## Tech Stack
Python · NumPy · sentence-transformers (MiniLM) · Gemini API · Streamlit · BM25 from scratch · pytest · ruff · GitHub Actions

## Quickstart
```bash
git clone https://github.com/Hetvi6122/Pharma_RAG.git && cd Pharma_RAG
pip install -e ".[dev,dense]"
pharmarag ingest --n 500
pharmarag search "Can acetaminophen cause liver damage?" --mode hybrid
pip install -e ".[llm]"    # then add GEMINI_API_KEY to .env
pharmarag ask "Can acetaminophen cause liver damage?"
pip install -e ".[app]" && streamlit run streamlit_app.py   # web app at localhost:8501
```
Use `--mode bm25` to skip the embedding model. Copy `.env.example` to `.env` for keys. Keys are never committed.

## Data
[openFDA Drug Label API](https://open.fda.gov/apis/drug/label/), public domain (U.S. FDA). Downloaded data is not committed; rebuild it with `pharmarag ingest`.

## Project Structure
```
src/pharmarag/
  ingest.py   # openFDA download + section-aware chunking
  bm25.py     # BM25 with an inverted index
  dense.py    # MiniLM embeddings + cosine search (cached)
  hybrid.py   # Reciprocal Rank Fusion
  rerank.py   # cross-encoder reranking of the top 20
  answer.py   # cited answers with Gemini, declines when sources don't cover it
  answer_eval.py # citation validity, relevance, refusal rate
  search.py   # one Searcher used by the CLI and the evaluator
  evaluate.py # Recall@k and MRR
  cli.py      # ingest / search / eval commands
eval/questions.jsonl   # 50 labeled questions
eval/unanswerable.jsonl # 10 questions labels can't answer
results/               # saved eval tables
tests/
```

## Disclaimer
Not medical advice. For educational and portfolio purposes only.

---
Built by Hetvi Patel · [LinkedIn](https://linkedin.com/in/hetvi-patel-a9b6341a4)
