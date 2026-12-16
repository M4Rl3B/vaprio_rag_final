"""Offline testy RAG integrácie, filtrovania a voľby modelu.

Nie je potrebný Groq kľúč ani bežiaca Ollama; HTTP odpovede sa simulujú.
"""
import json

import numpy as np
import pytest

import engine
import modely
import indexovanie
from core import corpus_records, load_ontology, parse_filters


@pytest.fixture(scope="module")
def sample():
    g, products, classes = load_ontology()
    return products, corpus_records(g, products, classes)


def test_ontology_is_used_in_rag(sample):
    products, documents = sample
    assert len(products) == 55
    assert any(d["kind"] == "ontologia-produkt" for d in documents)
    assert any(d["kind"] == "ontologia-vlastnost" for d in documents)
    assert any(d["kind"] == "pdf" and d["page"] > 0 for d in documents)


def test_exact_numeric_matches_are_ontology_product_ids(sample):
    products, documents = sample
    evidence = engine.build_evidence("Elektronická cigareta aspoň 30 W do 40 €", products,
                                     documents, "tfidf")
    assert {p["id"] for p in evidence.matches} == {
        "Vaprio_Jet_Pod_sada", "VapeGear_Flow_Pod", "Uwell_Caliburn_G4_Classic"
    }
    assert {d["product_id"] for d in evidence.sources}.issubset({p["id"] for p in evidence.matches})
    assert evidence.retrieval_seconds >= 0
    assert "Vaprio" in engine.matched_products_summary(evidence)


def test_no_matching_numeric_question_does_not_call_llm(sample, monkeypatch):
    products, documents = sample
    evidence = engine.build_evidence("cigaretu aspoň 999 W do 10 €", products, documents, "tfidf")
    assert evidence.no_matches
    answer, seconds = engine.generate(evidence, "groq", "openai/gpt-oss-20b", api_key="")
    assert "nemáme overený produkt" in answer
    assert seconds == 0


def test_fast_tfidf_fallback_returns_sources(sample):
    _, documents = sample
    top = engine.find_sources("VapeGear Flow pod kompatibilita", documents, "tfidf", count=7)
    assert top
    assert top[0]["score"] > 0
    assert any("VapeGear" in d["text"] for d in top)


def test_index_is_saved_and_invalidated(sample, monkeypatch, tmp_path):
    _, documents = sample
    docs = documents[:3]
    monkeypatch.setattr(indexovanie, "encode_texts", lambda texts, mode, **kw: np.asarray([
        [float(i+1), float(len(s) % 9 + 1)] for i, s in enumerate(texts)
    ], dtype=np.float32))
    assert indexovanie.create_index(docs, "fastembed", path=tmp_path) == 3
    assert indexovanie.is_index_ready(docs, "fastembed", path=tmp_path)
    assert not indexovanie.is_index_ready(docs + documents[3:4], "fastembed", path=tmp_path)
    assert not indexovanie.is_index_ready(docs, "ollama", path=tmp_path)
    results = engine.find_sources("test", docs, "fastembed", path=tmp_path, count=2)
    assert len(results) <= 2


def test_groq_sends_same_evidence_and_hides_key(sample, monkeypatch):
    products, documents = sample
    evidence = engine.build_evidence("cigareta aspoň 30 W do 40 €", products, documents, "tfidf")
    captured = []

    class Response:
        status_code = 200
        def raise_for_status(self):
            pass
        def json(self):
            return {"choices": [{"message": {"content": "Odporúčam Vaprio Jet Pod [ZDROJ 1]."}}]}

    def fake_post(url, **kwargs):
        captured.append((url, kwargs))
        return Response()

    monkeypatch.setattr(modely.requests, "post", fake_post)
    for model in ("openai/gpt-oss-20b", "openai/gpt-oss-120b"):
        answer, seconds = engine.generate(evidence, "groq", model, api_key="tajny-test-kluc")
        assert "Vaprio Jet" in answer
        assert seconds >= 0
    assert captured[0][1]["json"]["messages"] == captured[1][1]["json"]["messages"]
    assert captured[0][1]["json"]["model"] != captured[1][1]["json"]["model"]
    assert "tajny-test-kluc" not in json.dumps(captured[0][1]["json"])


def test_groq_model_listing_filter_and_rate_limit(monkeypatch):
    class Response:
        status_code = 200
        def raise_for_status(self): pass
        def json(self):
            return {"data": [{"id": "openai/gpt-oss-20b"}, {"id": "whisper-large-v3"},
                             {"id": "openai/gpt-oss-120b"}]}
    monkeypatch.setattr(modely.requests, "get", lambda *a, **k: Response())
    assert modely.get_groq_models("test") == ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
    class RateLimited:
        status_code = 429
    with pytest.raises(RuntimeError, match="limit"):
        modely._check_http(RateLimited())


def test_follow_up_preserves_earlier_numeric_conditions():
    prev = parse_filters("elektronickú cigaretu aspoň 30 W do 40 €")
    cur = parse_filters("a do 30 €?")
    merged = engine.merge_conditions(prev, cur)
    assert merged["min_power"] == 30
    assert merged["max_price"] == 30
    assert merged["category"] == "Elektronicke_cigarety"
