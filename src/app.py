"""Vstupný bod. Načítanie dát → otázka → vyhľadanie → odpoveď."""
import streamlit as st
from core import load_ontology, corpus_records, normalized
from engine import build_evidence, chat_answer
from modely import DEFAULT_GROQ_MODELS
import rozhranie as ui

st.set_page_config(page_title="Vaprio | Informačný RAG asistent", page_icon="🧩", layout="wide")
st.title("Vaprio — informačný RAG asistent")
st.caption("Zadanie 2   /   Ontológia RDF a OWL   /   11 tém s citáciami")

try:
    graph, products, classes = load_ontology()
    documents = corpus_records(graph, products, classes)
except Exception as exc:
    st.error(f"Kontrola podkladov zlyhala. {exc}")
    st.stop()

state = st.session_state
state.setdefault("history", [])
state.setdefault("groq_models", DEFAULT_GROQ_MODELS.copy())
with st.sidebar:
    quotes_only = st.checkbox("Iba citácie z PDF", value=False,
                              help="Predvolene model vysvetľuje vlastnými slovami. Zapnutím zobrazíš pôvodný odsek bez modelu.")
    provider, model, key, mode = ui.settings(products, classes, documents)

chat, catalog, info, pdf = st.tabs([
    "Otázky a vysvetlenia", "Katalóg", "Ako funguje RAG", "PDF podklady"])

with chat:
    st.write("Ako funguje žhavič? Čím sa líšia PG a VG? Čo znamená 1500 mAh?")
    st.caption("Katalóg môžeš filtrovať aj otázkou „Zariadenie aspoň 30 W do 40 €.“")
    for msg in state.history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["text"])
            ui.product_table(msg.get("matched", []))
            ui.source_details(msg.get("sources", []))
            if "model" in msg:
                st.caption(f"{msg['model']}  /  vyhľadanie {msg['retrieval']:.3f} s  /  generovanie {msg['duration']:.2f} s")

    if q := st.chat_input("Napíš otázku o elektronických cigaretách…"):
        followup = normalized(q.strip()).startswith(("a ", "lacnej", "drahs", "z nich", "ktory z"))
        history = state.history[-2:] if followup else []
        state.history.append(dict(role="user", text=q))
        try:
            with st.spinner("Vyhľadávam podklady a pripravujem odpoveď…"):
                e = build_evidence(q, products, documents, mode,
                                   state.get("last_conditions") if followup else None,
                                   state.get("last_question", "") if followup else "")
                answer, seconds, label = chat_answer(e, provider, model, key, history, quotes_only=quotes_only)
            state.last_question, state.last_conditions = q, e.conditions
            state.history.append(dict(role="assistant", text=answer, sources=e.sources,
                                      matched=e.matches, model=label, duration=seconds,
                                      retrieval=e.retrieval_seconds))
        except Exception as exc:
            state.history.append(dict(role="assistant", text=f"Odpoveď sa nepodarilo vytvoriť. {exc}"))
        st.rerun()

with catalog:
    ui.catalog(products)
with pdf:
    ui.pdfs(documents)
with info:
    st.markdown("""
**1. Podklady.** RDFLib spojí graf s parametrami CSV. Z PDF sa načítajú tematické odseky a katalógové listy.

**2. Vyhľadanie.** FastEmbed (MiniLM), Ollama alebo TF-IDF porovná otázku s textom. Zhodu témy posilňuje aj nadpis.

**3. Odpoveď.** Model vysvetľuje vlastnými slovami podľa vyhľadaných zdrojov. Ak výstup neprejde kontrolou, chat označí náhradný úryvok. Voľba „Iba citácie z PDF“ slúži na prečítanie pôvodného textu.

**4. Presné údaje.** Pri filtroch, cenách a doloženej kompatibilite využíva chat hodnoty z katalógu. Ceny sú historické.
    """)
