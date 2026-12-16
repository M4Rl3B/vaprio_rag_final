"""Vektorový index a textové vyhľadávanie."""
import json
import re
from pathlib import Path
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from core import INDEX_DIR, embeddings, hash_documents, index_ready, normalized

FASTEMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
OLLAMA_EMBED_MODEL = "mxbai-embed-large"
@lru_cache(maxsize=1)
def _fastembed():
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:
        raise RuntimeError("FastEmbed nie je nainštalovaný. V priečinku projektu spusti pip install -r instalacia/requirements.txt.") from exc
    return TextEmbedding(model_name=FASTEMBED_MODEL, threads=2)


def vector_model_id(mode: str) -> str:
    if mode == "fastembed":
        return "fastembed:" + FASTEMBED_MODEL
    if mode == "ollama":
        return "ollama:" + OLLAMA_EMBED_MODEL
    if mode == "tfidf":
        return "tfidf:char-ngrams-v1"
    raise ValueError("Neznámy spôsob vyhľadávania: " + mode)


def is_index_ready(documents: list[dict], mode: str, path: Path = INDEX_DIR) -> bool:
    if mode == "tfidf":
        return bool(documents)  # malý korpus; TF-IDF sa zostaví v pamäti pri otázke
    return index_ready(documents, vector_model_id(mode), path)


def encode_texts(texts: list[str], mode: str, *, query: bool = False) -> np.ndarray:
    if mode == "fastembed":
        data = list(_fastembed().embed(texts, batch_size=16))
        return np.asarray(data, dtype=np.float32)
    if mode == "ollama":
        return embeddings(texts, OLLAMA_EMBED_MODEL)
    raise ValueError("Režim TF-IDF nepoužíva sémantické embeddings.")


def create_index(documents: list[dict], mode: str, path: Path = INDEX_DIR) -> int:
    if not documents:
        raise ValueError("Nie sú načítané žiadne záznamy.")
    if mode == "tfidf":
        return len(documents)
    # Ollama je pôvodná metóda z videa; FastEmbed je ľahšia lokálna alternatíva.
    return _build_vector_index(documents, mode, path)


def _build_vector_index(documents: list[dict], mode: str, path: Path) -> int:
    pieces = []
    for start in range(0, len(documents), 16):
        batch = documents[start:start+16]
        pieces.append(encode_texts([d["text"] for d in batch], mode))
    vectors = np.vstack(pieces)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
    path.mkdir(parents=True, exist_ok=True)
    tmp_vectors = path / "vectors.tmp.npy"
    np.save(tmp_vectors, vectors)
    tmp_vectors.replace(path / "vectors.npy")
    manifest = {"digest": hash_documents(documents, vector_model_id(mode)),
                "mode": mode, "count": len(documents),
                "model": vector_model_id(mode)}
    tmp_manifest = path / "manifest.tmp.json"
    tmp_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_manifest.replace(path / "manifest.json")
    return len(documents)


def _term_boost(question: str, document: dict) -> float:
    q = normalized(question)
    words = set(re.findall(r"[a-z0-9]{4,}", q))
    stop = {"chcem", "hladam", "najdi", "prosim", "ktora", "ktory", "cigaretu", "cigareta", "elektronicku", "produkt", "vyber", "s", "alebo", "ktore", "cenu", "podla"}
    words -= stop
    target = normalized(document["text"])
    count = sum(word in target for word in words)
    bonus = min(.12, .018 * count)
    # Ak otázka uvádza presné meno produktu, preferovať jeho ontologický záznam.
    label = normalized(str(document.get("product_id") or "")).replace("_", " ")
    significant = [w for w in label.split() if len(w) >= 4]
    if document.get("product_id") and significant and sum(w in q for w in significant) >= min(2, len(significant)):
        bonus += .22
    return bonus


def find_sources(question: str, documents: list[dict], mode: str,
                 *, count: int = 7, path: Path = INDEX_DIR) -> list[dict]:
    if not documents:
        return []
    if mode == "tfidf":
        # Transparentný rýchly fallback bez generatívneho ani embedding modelu.
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True,
                              strip_accents="unicode", sublinear_tf=True)
        matrix = vec.fit_transform([d["text"] for d in documents])
        scores = (matrix @ vec.transform([question]).T).toarray().ravel()
    else:
        if not is_index_ready(documents, mode, path):
            raise RuntimeError("Sémantický index chýba alebo sa zmenili podklady. Klikni na Vytvoriť index.")
        matrix = np.load(path / "vectors.npy", allow_pickle=False)
        if matrix.shape[0] != len(documents):
            raise RuntimeError("Počet vektorov nezodpovedá dokumentom. Aktualizuj index.")
        qvec = encode_texts([question], mode, query=True)[0]
        qvec /= max(float(np.linalg.norm(qvec)), 1e-8)
        scores = matrix @ qvec
    scores = np.asarray(scores, dtype=float)
    scores += np.asarray([_term_boost(question, d) for d in documents])
    chosen = np.argsort(-scores)[:count]
    # Nízkorelevantné záznamy nepridávame len preto, aby bol plný počet k.
    return [{**documents[int(i)], "score": round(float(scores[int(i)]), 4)}
            for i in chosen if scores[int(i)] > 0.015]
