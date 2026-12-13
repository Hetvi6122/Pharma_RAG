# PharmaRAG

Ask plain-English questions about prescription drugs and get answers grounded in official FDA drug labels, with citations.

![CI](https://github.com/Hetvi6122/Pharma_RAG/actions/workflows/ci.yml/badge.svg)

> **Status: retrieval, cited answers and both evaluations done.** The agent and UI come next.

## Problem
Drug labels are long, dense documents. Keyword search misses paraphrases ("heart attack" vs "myocardial infarction") and pure semantic search can miss exact drug names. This project combines both and keeps every result tied to a drug and label section so answers can cite their source.

## Results
| Approach | Recall@5 | MRR@5 |
|---|---|---|
| BM25 (from scratch) | 0.700 | 0.585 |
| Dense (MiniLM) | **0.840** | **0.736** |
| Hybrid (RRF, equal weights) | 0.780 | 0.720 |

50 questions over 25 prescription drugs, searched against 8,491 label chunks. A hit means a chunk from the right drug and the right label section appears in the top 5. Reproduce with `pharmarag ingest --n 500 --with-eval && pharmarag eval --k 5`.

**Finding:** dense retrieval beat BM25 by 14 points of Recall@5. Equal-weight hybrid landed between them: fusing in BM25's weaker rankings pulled some correct dense hits out of the top 5. Next: weighted fusion and a cross-encoder reranker.

### Answer quality (`pharmarag ask`, gemini-3.5-flash-lite over dense top-5)
| Metric | Value |
|---|---|
| Answered (of 50 answerable questions) | 0.820 |
| Answers with valid citations | 1.000 |
| Answer cites the right drug + label section | 0.760 |
| ...when retrieval found the right section | 0.905 |
| Citation precision | 0.878 |
| Declined unanswerable questions (n=10) | 1.000 |

Every answer is cited, and the model declined all 10 questions the labels cannot answer (price, insurance, manufacturer). Most misses trace back to retrieval: in 6 of the 9 declined questions, the right section was not in the top 5, so declining was the correct behavior. Reproduce with `pharmarag answer-eval --model gemini-3.5-flash-lite`.

## Architecture
```
openFDA label API -> section-aware chunking (200 words, 40 overlap) -> BM25 index + MiniLM embeddings -> Reciprocal Rank Fusion -> top-k cited chunks
```

## Tech Stack
Python · NumPy · sentence-transformers (MiniLM) · Gemini API · BM25 from scratch · pytest · ruff · GitHub Actions

## Quickstart
```bash
git clone https://github.com/Hetvi6122/Pharma_RAG.git && cd Pharma_RAG
pip install -e ".[dev,dense]"
pharmarag ingest --n 500
pharmarag search "Can acetaminophen cause liver damage?" --mode hybrid
pip install -e ".[llm]"    # then add GEMINI_API_KEY to .env
pharmarag ask "Can acetaminophen cause liver damage?"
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
