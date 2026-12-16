"""Streamlit – nastavenia, zdroje, katalóg a PDF."""
import csv
import io
import os
from pathlib import Path
import pandas as pd
import requests
import streamlit as st
from core import CSV_FILE, PDF_DIR, ollama_status, read_csv_params
from indexovanie import is_index_ready, create_index
from modely import DEFAULT_GROQ_MODELS, get_groq_models


def settings(products, classes, documents):
    st.header("1. Jazykový model")
    provider_label = st.radio("Kde sa generuje odpoveď?", ["☁️ Groq (cloud — rýchle)", "💻 Ollama (lokálne)"],
                              index=1, help="Výber modelu nezmení dáta ontológie ani vyhľadávanie.")
    provider = "groq" if provider_label.startswith("☁️") else "ollama"
    groq_key = ""
    if provider == "groq":
        env_key = os.environ.get("GROQ_API_KEY", "")
        groq_key = st.text_input("Groq API kľúč", value=env_key, type="password",
                                 help="Kľúč sa neukladá do súborov projektu. Je iba v aktuálnom behu aplikácie.")
        st.markdown("[Vytvoriť Groq API kľúč](https://console.groq.com/keys) · "
                    "[Dostupné modely](https://console.groq.com/docs/models)")
        if st.button("Načítať aktuálne dostupné cloudové modely", width="stretch"):
            try:
                st.session_state.groq_models = get_groq_models(groq_key)
                if not st.session_state.groq_models:
                    st.warning("Nenašli sa vhodné modely pre tento účet.")
            except Exception as exc:
                st.error(str(exc))
        available = st.session_state.groq_models or DEFAULT_GROQ_MODELS
        model = st.selectbox("Model pre odpovede", available, index=0)
        st.caption("Do Groq sa odošle otázka a vybrané textové úryvky z RDF/PDF. "
                   "Celý katalóg, súbory a ich index zostávajú na tvojom PC.")
        if not groq_key.strip():
            st.warning("Na generovanie cez Groq potrebuješ API kľúč. Bez neho funguje katalóg a filtre.")
    else:
        try:
            local_models = [m for m in ollama_status() if "embed" not in m and "mxbai" not in m]
        except requests.RequestException:
            local_models = []
        local_models.sort(key=lambda name: (name != "qwen3:4b", name))
        model = st.selectbox("Lokálny jazykový model", local_models or ["qwen3:4b"], index=0)
        if not local_models:
            st.warning("Ollama nie je dostupná alebo v nej nie je chat model. Spusti Pripravit_Ollama.bat.")
        st.caption("Ollama generuje bez posielania údajov do cloudového API.")

    st.divider()
    st.header("2. RAG vyhľadávanie")
    search_mode_label = st.selectbox("Metóda vyhľadávania", [
        "Sémantické — FastEmbed (odporúčané)",
        "Sémantické — Ollama (podľa videa)",
        "Textové — TF-IDF (bez sťahovania modelu)",
    ])
    search_mode = "fastembed" if search_mode_label.startswith("Sémantické — Fast") else (
        "ollama" if "Ollama" in search_mode_label else "tfidf")
    ready = is_index_ready(documents, search_mode)
    if search_mode == "tfidf":
        st.info("Textový index funguje okamžite; je rýchly, ale nemusí rozumieť parafrázam tak dobre ako embeddings.")
    elif ready:
        st.success("Sémantický vektorový index je pripravený.")
    else:
        st.warning("Kým obnovíš index, vyhľadávanie používa textový režim TF-IDF.")
    if st.button("🔄 Vytvoriť / aktualizovať RAG index", width="stretch"):
        try:
            with st.spinner("Spracúvam ontológiu a PDF, vytváram index..."):
                n = create_index(documents, search_mode)
            st.success(f"Index obsahuje {n} záznamov.")
            st.rerun()
        except Exception as exc:
            st.error(f"Index nebolo možné vytvoriť: {exc}")
    st.caption(f"OWL triedy: {len(classes)} · RDF jednotlivci: {len(products)} · RAG záznamy: {len(documents)}")
    st.divider()
    st.header("3. Podklady")
    additions = st.file_uploader("Pridať PDF", type=["pdf"], accept_multiple_files=True)
    if st.button("Uložiť PDF", disabled=not additions, width="stretch"):
        PDF_DIR.mkdir(parents=True, exist_ok=True)
        for uploaded in additions:
            if len(uploaded.getvalue()) > 12_000_000:
                st.warning(f"PDF {uploaded.name} presahuje limit 12 MB, neuložené.")
                continue
            if (PDF_DIR / Path(uploaded.name).name).exists():
                st.warning("Súbor už existuje. Použi jedinečný názov.")
                continue
            (PDF_DIR / Path(uploaded.name).name).write_bytes(uploaded.getvalue())
        st.success("PDF pridané. Znovu vytvor index pre sémantický režim.")
        st.rerun()
    if st.button("Vymazať chat", width="stretch"):
        st.session_state.history = []
        st.session_state.last_conditions = None
        st.session_state.last_question = ""
        st.rerun()
    return provider, model, groq_key, search_mode if ready else 'tfidf'


def source_details(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Zdroje RAG ({len(sources)})"):
        for i, d in enumerate(sources, 1):
            label = f"[ZDROJ {i}] **{d.get('source', '')}** · {d.get('kind', '')}"
            if d.get("page"):
                label += f" · str. {d['page']}"
            st.markdown(label)
            st.text(d.get("text", ""))
            st.divider()


def product_table(matches: list[dict]) -> None:
    if not matches:
        return
    rows = [{"Produkt": p["name"], "Cena (€)": p.get("price"),
             "Max. výkon (W)": p.get("power"), "Batéria (mAh)": p.get("battery")} for p in matches]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Zdroj": st.column_config.LinkColumn("Vaprio.sk", display_text="Otvoriť")})



def pdfs(documents):
    st.subheader('PDF zapojené do RAG')
    st.info('Všetkých 11 tém má vlastné vysvetlenie a zdroje. V súboroch 10 a 11 nasledujú aj katalógové prílohy.')
    pdf_records = [d for d in documents if d['kind'] == 'pdf']
    for pdf_path in sorted(PDF_DIR.glob('*.pdf')):
        chunks = [d for d in pdf_records if d['source'] == pdf_path.name]
        st.markdown('**' + pdf_path.name + '**')
        st.caption(f"Strany s extrahovaným textom: {len({d['page'] for d in chunks})} · úryvky v RAG: {len(chunks)}")
        st.download_button('Otvoriť / stiahnuť PDF', pdf_path.read_bytes(), file_name=pdf_path.name, mime='application/pdf', key='pdf_'+pdf_path.name)
        if not chunks:
            st.warning('Z PDF sa nepodarilo získať text. Skenované dokumenty potrebujú OCR.')
    st.caption('Vyskúšaj otázku „Ako funguje žhavič?“ a skontroluj odsek v PDF 09.')


def catalog(products):
    st.subheader("Katalóg previazaný s OWL jednotlivcami")
    commercial = [p for p in products if p.get("is_catalog_product")]
    st.success(f"Načítaných {len(products)} RDF jednotlivcov, z toho {len(commercial)} samostatných produktových záznamov (nie potvrdenie aktuálnej dostupnosti). "
               f"Ceny máme pri {sum(p['price'] is not None for p in commercial)} z nich.")
    st.caption("Pôvodné údaje: 18. 11. 2026. Technické rozšírenia z webových podkladov a PDF: 1. 12. 2026, bez dopĺňania cien. "
               "Neznáme parametre sa nechávajú prázdne.")
    rows = []
    for p in products:
        vals = p["properties"]
        field = lambda name: "; ".join(vals.get(name, []))
        rows.append({"Produkt": p["name"], "OWL ID": p["id"], "Triedy": ", ".join(p["types"]),
                     "Cena (€)": p["price"], "Max výkon (W)": p["power"],
                     "Batéria (mAh)": p["battery"], "Objem (ml)": field("objem_ml"),
                     "Odpor (Ω)": field("odpory_ohm"),
                     "Nikotín pri náplni (mg/ml)": field("koncentracia_nikotinu_mg_ml") or field("varianty_nikotinu_mg_ml"),
                     "Kompatibilita": field("kompatibilita"),
                     "Zdroj": p.get("product_url")})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True,
                 column_config={"Zdroj": st.column_config.LinkColumn("Vaprio.sk", display_text="Otvoriť")})
    st.download_button("Stiahnuť aktuálne CSV parametrov", CSV_FILE.read_bytes(),
                       file_name="parametre_produktov.csv", mime="text/csv")
    csv_upload = st.file_uploader("Nahrať opravený katalóg CSV", type="csv", key="csv_catalog")
    if st.button("Uložiť nahraté CSV", disabled=csv_upload is None):
        try:
            raw = csv_upload.getvalue()
            items = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
            expected = set(read_csv_params())
            found = [row.get("id_ontologie", "") for row in items]
            if len(found) != len(expected) or set(found) != expected:
                st.error(f"CSV musí zachovať ID pôvodných {len(expected)} jednotlivcov, bez duplicít.")
            elif not {"id_ontologie", "cena_eur", "vykon_w", "stav_zaznamu"}.issubset(items[0]):
                st.error("CSV neobsahuje povinné stĺpce.")
            else:
                for item in items:
                    for key in ("cena_eur", "vykon_w", "kapacita_baterie_mah"):
                        raw_num = (item.get(key) or "").strip().replace(",", ".")
                        if raw_num and float(raw_num) < 0:
                            raise ValueError(f"Záporná hodnota {key} v {item['id_ontologie']}")
                from priprav_pdf import build
                CSV_FILE.write_bytes(raw)
                build()
                st.success("CSV aktualizované. Ak používaš sémantické vyhľadávanie, obnov index.")
                st.rerun()
        except Exception as exc:
            st.error(f"Nesprávny CSV súbor: {exc}")
