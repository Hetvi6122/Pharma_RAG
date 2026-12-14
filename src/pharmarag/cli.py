"""Command line.

pharmarag ingest --n 500 --with-eval      # random labels + labels for the eval drugs
pharmarag search "question" --mode hybrid
pharmarag eval --k 5                      # Recall@k and MRR for bm25, dense, hybrid
pharmarag ask "question"                  # cited answer from Gemini over the top chunks
pharmarag answer-eval                     # answer quality on answerable + unanswerable Qs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pharmarag.evaluate import answerable, evaluate, load_questions, to_markdown
from pharmarag.ingest import (
    dedupe,
    fetch_labels,
    fetch_labels_for_drugs,
    label_to_chunks,
    read_jsonl,
    write_jsonl,
)
from pharmarag.search import MODES, Searcher

CHUNKS = Path("data/chunks.jsonl")
EMB_CACHE = Path("data/emb.npy")
QUESTIONS = Path("eval/questions.jsonl")
RESULTS = Path("results")


def cmd_ingest(args) -> None:
    labels = fetch_labels(n=args.n)
    if args.with_eval:
        generics = sorted({q["generic"] for q in load_questions(QUESTIONS)})
        extra, missing = fetch_labels_for_drugs(generics)
        labels = dedupe(labels + extra)
        if missing:
            print(f"Not found on openFDA: {', '.join(missing)}")
    chunks = [c for label in labels for c in label_to_chunks(label)]
    write_jsonl(chunks, CHUNKS)
    EMB_CACHE.unlink(missing_ok=True)  # corpus changed, so old embeddings are stale
    print(f"{len(labels)} labels -> {len(chunks)} chunks -> {CHUNKS}")


def cmd_search(args) -> None:
    chunks = read_jsonl(CHUNKS)
    searcher = Searcher(chunks, use_dense=args.mode != "bm25")
    for rank, (i, score) in enumerate(searcher.search(args.query, args.mode, args.k), start=1):
        c = chunks[i]
        print(f"\n[{rank}] {c['drug']} | {c['section']} | score={score:.4f}")
        print(f"    {c['text'][:300]}...")


def cmd_ask(args) -> None:
    from pharmarag.answer import answer, format_answer, load_env, make_gemini

    load_env()
    chunks = read_jsonl(CHUNKS)
    searcher = Searcher(chunks, use_dense=args.mode != "bm25")
    top = [chunks[i] for i, _ in searcher.search(args.question, args.mode, args.k)]
    result = answer(args.question, top, make_gemini(args.model))
    print(format_answer(result))


def cmd_models(args) -> None:
    from google import genai

    from pharmarag.answer import get_api_key, load_env

    load_env()
    client = genai.Client(api_key=get_api_key())
    for m in client.models.list():
        if "generateContent" in (m.supported_actions or []):
            print(m.name.removeprefix("models/"))


def cmd_answer_eval(args) -> None:
    import os

    from pharmarag import answer_eval as ae
    from pharmarag.answer import DEFAULT_MODEL, load_env, make_gemini

    load_env()
    model = args.model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
    tag = model if args.mode == "dense" else f"{model}_{args.mode}"
    cache = RESULTS / f"answers_cache_{tag}.jsonl"  # one cache per model + retrieval mode
    if args.fresh:
        cache.unlink(missing_ok=True)
    chunks = read_jsonl(CHUNKS)
    searcher = Searcher(chunks, use_dense=True)
    generate = ae.with_retry(make_gemini(model))
    qs = load_questions(QUESTIONS)[: args.limit]
    unq = load_questions(Path("eval/unanswerable.jsonl"))[: args.limit]
    print(f"Answering {len(qs)} + {len(unq)} questions (~{args.pause:.0f}s apart)...")
    rows_a = ae.run(searcher, qs, generate, mode=args.mode, pause=args.pause, cache=cache)
    rows_u = ae.run(searcher, unq, generate, mode=args.mode, pause=args.pause, cache=cache)
    table = ae.to_markdown(ae.summarize(rows_a, rows_u), model, args.mode)
    print("\n" + table)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"answers_{tag}.md").write_text(table + "\n")
    print(f"\nSaved to {RESULTS}/answers_{tag}.md (per-question rows in {cache})")


def cmd_eval(args) -> None:
    chunks = read_jsonl(CHUNKS)
    questions, missing = answerable(load_questions(QUESTIONS), chunks)
    if missing:
        print(f"Skipping {len(missing)} questions the corpus cannot answer: "
              f"{', '.join(q['id'] for q in missing)}")
    use_dense = any(m != "bm25" for m in args.modes)
    searcher = Searcher(chunks, use_dense=use_dense)
    results = evaluate(searcher, questions, args.modes, k=args.k)

    table = to_markdown(results, args.k)
    print(f"\nCorpus: {len(chunks)} chunks\n\n{table}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "retrieval.md").write_text(
        f"Corpus: {len(chunks)} chunks. Skipped (not in corpus): {len(missing)}.\n\n{table}\n"
    )
    (RESULTS / "retrieval.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {RESULTS}/retrieval.md and retrieval.json")


def main() -> None:
    p = argparse.ArgumentParser(prog="pharmarag")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("ingest", help="download labels from openFDA and chunk them")
    pi.add_argument("--n", type=int, default=500)
    pi.add_argument("--with-eval", action="store_true", help="also fetch the eval set's drugs")
    pi.set_defaults(func=cmd_ingest)

    ps = sub.add_parser("search", help="search the chunks")
    ps.add_argument("query")
    ps.add_argument("--mode", choices=MODES, default="hybrid")
    ps.add_argument("--k", type=int, default=5)
    ps.set_defaults(func=cmd_search)

    pe = sub.add_parser("eval", help="Recall@k and MRR on eval/questions.jsonl")
    pe.add_argument("--k", type=int, default=5)
    pe.add_argument("--modes", nargs="+", choices=MODES, default=["bm25", "dense", "hybrid"])
    pe.set_defaults(func=cmd_eval)

    pa = sub.add_parser("ask", help="answer a question with citations (needs GEMINI_API_KEY)")
    pa.add_argument("question")
    pa.add_argument("--mode", choices=MODES, default="dense")
    pa.add_argument("--k", type=int, default=5)
    pa.add_argument("--model", default=None, help="Gemini model (default: GEMINI_MODEL or built-in)")
    pa.set_defaults(func=cmd_ask)

    pq = sub.add_parser("answer-eval", help="answer quality on the eval sets (calls Gemini)")
    pq.add_argument("--limit", type=int, default=None, help="only the first N of each set")
    pq.add_argument("--pause", type=float, default=4.0, help="seconds between API calls")
    pq.add_argument("--model", default=None)
    pq.add_argument("--mode", choices=MODES, default="dense", help="retrieval mode")
    pq.add_argument("--fresh", action="store_true", help="ignore cached answers")
    pq.set_defaults(func=cmd_answer_eval)

    pm = sub.add_parser("models", help="list Gemini models your key can use")
    pm.set_defaults(func=cmd_models)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
