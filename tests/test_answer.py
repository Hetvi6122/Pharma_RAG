from pharmarag.answer import (
    NOT_FOUND,
    answer,
    build_prompt,
    format_answer,
    load_env,
    parse_citations,
)

CHUNKS = [
    {"drug": "Tylenol", "generic_name": "ACETAMINOPHEN", "section": "Warnings",
     "text": "Severe liver damage may occur if you take more than 4,000 mg in 24 hours.",
     "chunk_id": "a:warnings:0"},
    {"drug": "Glucophage", "generic_name": "METFORMIN", "section": "Adverse Reactions",
     "text": "Diarrhea, nausea and vomiting were the most common reactions.",
     "chunk_id": "b:adverse_reactions:0"},
]


def fake_llm(reply):
    calls = []

    def generate(system, prompt):
        calls.append((system, prompt))
        return reply

    generate.calls = calls
    return generate


def test_build_prompt_numbers_sources():
    p = build_prompt("Can acetaminophen hurt the liver?", CHUNKS)
    assert "[1] Tylenol (ACETAMINOPHEN), Warnings:" in p
    assert "[2] Glucophage (METFORMIN), Adverse Reactions:" in p
    assert p.endswith("Question: Can acetaminophen hurt the liver?\nAnswer:")


def test_parse_citations_valid_invalid_and_dedup():
    valid, invalid = parse_citations("A [2]. B [1][2]. C [7].", n_sources=2)
    assert valid == [2, 1]
    assert invalid == [7]


def test_answer_maps_citations_to_drug_and_section():
    llm = fake_llm("Yes, it can cause severe liver damage above 4,000 mg a day [1].")
    r = answer("liver?", CHUNKS, llm)
    assert r["found"] and r["warnings"] == []
    assert r["sources"] == [{"n": 1, "drug": "Tylenol", "section": "Warnings",
                             "chunk_id": "a:warnings:0"}]
    assert len(llm.calls) == 1


def test_answer_not_in_labels():
    r = answer("What color is the pill?", CHUNKS, fake_llm(NOT_FOUND))
    assert not r["found"] and r["sources"] == []


def test_answer_warns_on_missing_or_fake_citations():
    assert "no citations" in answer("q", CHUNKS, fake_llm("It is fine."))["warnings"][0]
    r = answer("q", CHUNKS, fake_llm("Something [5]."))
    assert any("do not exist" in w for w in r["warnings"])


def test_format_answer_has_sources_and_disclaimer():
    out = format_answer(answer("q", CHUNKS, fake_llm("Liver damage risk [1].")))
    assert "[1] Tylenol, Warnings" in out and "Not medical advice" in out


def test_load_env_reads_keys(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# comment\nGEMINI_API_KEY='abc123'\nEMPTY=\n")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    load_env(env)
    import os
    assert os.environ["GEMINI_API_KEY"] == "abc123"


def test_ask_question_retrieves_then_answers():
    from pharmarag.answer import ask_question

    class FakeSearcher:
        chunks = CHUNKS

        def search(self, q, mode, k):
            assert mode == "rerank" and k == 1
            return [(0, 1.0)]

    result, top = ask_question("liver?", FakeSearcher(), fake_llm("Liver risk [1]."), k=1)
    assert top == [CHUNKS[0]] and result["sources"][0]["drug"] == "Tylenol"
