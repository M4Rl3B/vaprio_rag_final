"""RAG jadro: presna RDF ontologia, lokalne vektory a Ollama API.
Data z ontologie, PDF a manualneho CSV sa nezamienaju.
"""
from __future__ import annotations
import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import requests
from pypdf import PdfReader
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
PDF_DIR = DATA / "pdf"
ONTOLOGY = DATA / "ontologia.rdf"
CSV_FILE = DATA / "parametre_produktov.csv"
INDEX_DIR = BASE / ".index"
OLLAMA_URL = "http://127.0.0.1:11434"
NUMBER_FIELDS = ("cena_eur", "vykon_w", "kapacita_baterie_mah")


def local(iri: Any) -> str:
    s = str(iri)
    return s.rsplit("#", 1)[-1].rsplit("/", 1)[-1] if s else ""


def pretty(iri: Any) -> str:
    return local(iri).replace("_", " ")


def normalized(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def num(raw: Any) -> float | None:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        return float(str(raw).strip().replace(",", "."))
    except (ValueError, TypeError):
        return None


def first_literal(g: Graph, subject: URIRef, property_local: str) -> str | None:
    for prop, val in g.predicate_objects(subject):
        if isinstance(val, Literal) and local(prop) == property_local:
            return str(val)
    return None


def classes_of(g: Graph, subject: URIRef) -> list[str]:
    result: set[str] = set()
    todo = [c for c in g.objects(subject, RDF.type) if isinstance(c, URIRef) and c not in (OWL.NamedIndividual, OWL.Thing)]
    while todo:
        c = todo.pop()
        name = local(c)
        if name in result:
            continue
        result.add(name)
        todo += [p for p in g.objects(c, RDFS.subClassOf) if isinstance(p, URIRef) and p != OWL.Thing]
    return sorted(result)


def read_csv_params(path: Path = CSV_FILE) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as fp:
        result = {}
        for row in csv.DictReader(fp):
            key = (row.get("id_ontologie") or "").strip()
            if key:
                result[key] = {k: (v or "").strip() for k,v in row.items() if k}
        return result


def load_ontology(path: Path = ONTOLOGY, csv_path: Path = CSV_FILE):
    g = Graph()
    g.parse(str(path), format="xml")
    extension = Path(path).parent / 'rozsirenie.ttl'
    if extension.exists():
        g.parse(str(extension), format='turtle')
    manuals = Path(path).parent / 'manualy.ttl'
    if manuals.exists():
        g.parse(str(manuals), format='turtle')
    params = read_csv_params(csv_path)
    products = []
    for subj in sorted(set(g.subjects(RDF.type, OWL.NamedIndividual)), key=local):
        if not isinstance(subj, URIRef):
            continue
        code = local(subj)
        name = first_literal(g, subj, "nazov_produktu") or str(g.value(subj, RDFS.label) or pretty(subj))
        properties: dict[str, list[str]] = {}
        relations: list[dict[str, str]] = []
        for pred, value in g.predicate_objects(subj):
            if pred in (RDF.type, RDFS.label):
                continue
            key = local(pred)
            if isinstance(value, URIRef):
                rel_name = first_literal(g, value, "nazov_produktu") or str(g.value(value, RDFS.label) or pretty(value))
                relations.append({"vztah":key, "ciel":rel_name, "ciel_id":local(value)})
            elif isinstance(value, Literal):
                properties.setdefault(key, []).append(str(value))
        added = params.get(code, {})
        # Parametre z Vaprio.sk sa viazu na IRI konkretneho jednotlivca.
        # Zdrojova OWL ontologia sa nemeni; CSV je oddelena overena datova vrstva.
        for key, value in added.items():
            if key in ("id_ontologie", "nazov_produktu", "zdroj_parametrov") or not value:
                continue
            if not properties.get(key):
                properties[key] = [value]
        types = classes_of(g, subj)
        record = {
            "id":code, "name":name, "iri":str(subj), "types":types,
            "properties":properties, "relations":relations,
            "price":num((properties.get("cena_eur") or [None])[0]),
            "power":num((properties.get("vykon_w") or [None])[0]),
            "battery":num((properties.get("kapacita_baterie_mah") or [None])[0]),
            "params_source": added.get("zdroj_parametrov", ""),
            "status": added.get("stav_zaznamu", "predajny_produkt"),
            "product_url": added.get("odkaz_na_produkt", ""),
            "is_catalog_product": added.get("stav_zaznamu", "predajny_produkt") == "predajny_produkt" and "modelova" not in normalized(name) and "vnutorna" not in normalized(name),
        }
        products.append(record)
    named_classes = sorted({local(s) for s in g.subjects(RDF.type, OWL.Class) if isinstance(s, URIRef)})
    return g, products, named_classes


def corpus_records(g: Graph, products: list[dict], named_classes: list[str], pdf_dir: Path = PDF_DIR) -> list[dict]:
    documents: list[dict] = []
    for p in products:
        lines = [f"Produkt: {p['name']}", f"Identifikator: {p['id']}",
                 f"Triedy ontologie: {', '.join(p['types'])}"]
        for key,vals in sorted(p["properties"].items()):
            if key not in ("nazov_produktu",):
                lines.append(f"{pretty(key)}: {'; '.join(vals)}")
        for rel in sorted(p["relations"],key=lambda r:(r["vztah"],r["ciel_id"])):
            lines.append(f"Objektovy vztah {pretty(rel['vztah'])}: {rel['ciel']}")
        if p["params_source"]:
            lines.append("Zdroj doplnenych parametrov: " + p["params_source"])
        documents.append({"id":"owl-product:"+p["id"], "kind":"ontologia-produkt",
                          "source":("rozsirenie.ttl" if p['id'].startswith('EXT_') else "manualy.ttl" if p['id'].startswith('PDF_') else "ontologia.rdf + parametre_produktov.csv"), "page":None, "product_id":p["id"], "text":"\n".join(lines)})
    for cls in named_classes:
        uri = next((s for s in g.subjects(RDF.type, OWL.Class) if isinstance(s, URIRef) and local(s)==cls), None)
        if uri is None: continue
        parents = sorted({pretty(x) for x in g.objects(uri,RDFS.subClassOf) if isinstance(x,URIRef)})
        comments = [str(x) for x in g.objects(uri,RDFS.comment)]
        children = sorted({pretty(x) for x in g.subjects(RDFS.subClassOf,uri) if isinstance(x,URIRef)})
        text = f"Trieda ontologie: {pretty(cls)}\nNadtriedy: {', '.join(parents) or 'nezadane'}\nPodtriedy: {', '.join(children) or 'nezadane'}"
        if comments: text += "\nPopis: " + " ".join(comments)
        documents.append({"id":"owl-class:"+cls,"kind":"ontologia-trieda", "source":"ontologia.rdf", "page":None,"product_id":None,"text":text})
    for prop_type in (OWL.ObjectProperty, OWL.DatatypeProperty):
        for subj in sorted(set(g.subjects(RDF.type,prop_type)),key=local):
            if not isinstance(subj,URIRef): continue
            domains = sorted(pretty(x) for x in g.objects(subj,RDFS.domain) if isinstance(x,URIRef))
            ranges = sorted(pretty(x) for x in g.objects(subj,RDFS.range) if isinstance(x,URIRef))
            label = 'objektova vlastnost' if prop_type == OWL.ObjectProperty else 'datova vlastnost'
            content = f"{label}: {pretty(subj)}. Domena: {', '.join(domains) or 'bez priamej definicie'}. Rozsah: {', '.join(ranges) or 'bez priamej definicie'}."
            documents.append({"id":"owl-property:"+local(subj),"kind":"ontologia-vlastnost", "source":"ontologia.rdf","page":None,"product_id":None,"text":content})
    if pdf_dir.exists():
        mapping_path = pdf_dir.parent / 'pdf_catalog_map.json'
        mapping = json.loads(mapping_path.read_text(encoding='utf-8')) if mapping_path.exists() else {}
        topics = pdf_dir.parent / 'information_topics.json'
        info = {t['file']: t for t in json.loads(topics.read_text(encoding='utf8'))} if topics.exists() else {}
        for path in sorted(pdf_dir.glob("*.pdf")):
            try:
                reader = PdfReader(str(path))
            except Exception:
                continue
            for n,page in enumerate(reader.pages,1):
                product_id = mapping.get(path.name, {}).get(str(n))
                product = next((p for p in products if p['id'] == product_id), None)
                content = re.sub(r"\s+"," ",page.extract_text() or "").strip()
                if not content: continue
                if n == 1 and path.name in info:
                    topic = info[path.name]
                    parts = re.split('|'.join(map(re.escape,topic['headings'])), content.split('ZDROJE /')[0])
                    if len(parts) != len(topic['headings']) + 1:
                        raise ValueError(f"Zmenili sa nadpisy v {path.name}. Obnov tematické PDF.")
                    for i,(heading,body) in enumerate(zip(topic['headings'],parts[1:])):
                        documents.append(dict(id=f"pdf:{path.name}:1:{i}", kind="pdf", source=path.name,
                                              page=1, product_id=None, terms=topic['terms'], heading=heading,
                                              text=heading + "\n" + body.strip()))
                    continue
                # Chunking po cca 950 znakoch s prekrytim 150 znakov.
                step = 800
                for start in range(0,len(content),step):
                    chunk = content[start:start+950].strip()
                    if not chunk: continue
                    documents.append({"id":f"pdf:{path.name}:{n}:{start}", "kind":"pdf", "source":path.name,
                                      "page":n,"product_id":product_id,
                                      "text":(f"Produkt: {product['name']}\n" if product else '') + chunk})
    return documents


def parse_filters(query: str) -> dict[str, Any]:
    q = normalized(query)
    q = re.sub(r"\s+", " ", q)
    decimal = r"(\d+(?:[.,]\d+)?)"
    def grab(pattern):
        m = re.search(pattern,q)
        return num(m.group(1)) if m else None
    # "pod 40 eur" je predlozka pod = below, nie typ cartridge.
    max_price = grab(r"(?:\bdo|\bpod|\bmax\.?|\bmaximalne|\bnajviac|\bneprekroci)\s*"+decimal+r"\s*(?:€|eur\b|euro\b)")
    min_price = grab(r"(?:\bod|\bnad|\bmin\.?|\bminimalne|\baspon|\bnajmenej)\s*"+decimal+r"\s*(?:€|eur\b|euro\b)")
    min_power = grab(r"(?:\baspon|\bminimalne|\bmin\.?|\bod|\bnajmenej|\bnad)\s*"+decimal+r"\s*w(?:att)?\b")
    max_power = grab(r"(?:\bdo|\bmax\.?|\bmaximalne|\bnajviac|\bpod)\s*"+decimal+r"\s*w(?:att)?\b")
    if min_power is None and max_power is None:
        exact_power = grab(r"(?:s vykonom|vykon|presne)\s*"+decimal+r"\s*w(?:att)?\b")
        if exact_power is not None:
            min_power = max_power = exact_power
    category = None
    min_battery = grab(r'(?:aspon|minimalne|najmenej|od)\s*'+decimal+r'\s*mah\b')
    max_battery = grab(r'(?:do|maximalne|najviac)\s*'+decimal+r'\s*mah\b')
    if min_battery is None and max_battery is None:
        exact_battery = grab(decimal+r'\s*mah\b')
        min_battery = max_battery = exact_battery
    if re.search(r"cigar|e-cigar|\bvape\b|zariaden|pod system",q): category = "Elektronicke_cigarety"
    elif re.search(r"liquid|napln|nikotinov|nic salt",q): category = "Naplne"
    elif re.search(r"tank|atomizer",q): category = "Tanky_a_mody"
    elif re.search(r"bater|nabij|clank",q): category = "Baterie_a_nabijanie"
    elif re.search(r"prislusenstv|nahradny pod|cartridge|zhaviac",q): category = "Prislusenstvo_k_cigaretam"
    if re.search(r"nahradn\w* pod|cartridge|zhaviac", q):
        category = "Prislusenstvo_k_cigaretam"
    if (min_battery is not None or max_battery is not None) and not re.search(r"samostatn|clanok|clanky",q):
        if category in (None,"Baterie_a_nabijanie"): category = "Elektronicke_cigarety"
    if min_power is not None or max_power is not None:
        category = category or "Elektronicke_cigarety"
    return {"max_price":max_price,"min_price":min_price,"min_power":min_power,"max_power":max_power,"category":category,
            'min_battery':min_battery,'max_battery':max_battery,
            "has_numeric":any(n is not None for n in (max_price,min_price,min_power,max_power,min_battery,max_battery))}


def filter_products(products: list[dict], conditions: dict[str,Any]) -> tuple[list[dict],int]:
    results, incomplete = [],0
    for p in products:
        if not p.get("is_catalog_product",True): continue
        if conditions.get("category") and conditions["category"] not in p.get("types",[]): continue
        needs_price = conditions.get("max_price") is not None or conditions.get("min_price") is not None
        needs_power = conditions.get("max_power") is not None or conditions.get("min_power") is not None
        if conditions.get('min_battery') is not None or conditions.get('max_battery') is not None:
            if p.get('battery') is None:
                incomplete += 1
                continue
            if conditions.get('min_battery') is not None and p['battery'] < conditions['min_battery']: continue
            if conditions.get('max_battery') is not None and p['battery'] > conditions['max_battery']: continue
        if (needs_price and p.get("price") is None) or (needs_power and p.get("power") is None):
            incomplete += 1
            continue
        if conditions.get("max_price") is not None and p["price"] > conditions["max_price"]: continue
        if conditions.get("min_price") is not None and p["price"] < conditions["min_price"]: continue
        if conditions.get("min_power") is not None and p["power"] < conditions["min_power"]: continue
        if conditions.get("max_power") is not None and p["power"] > conditions["max_power"]: continue
        results.append(p)
    results.sort(key=lambda x: (x.get("price") is None,x.get("price") or 0,x["name"].lower()))
    return results, incomplete


def hash_documents(documents: list[dict], model: str) -> str:
    blob = json.dumps({"documents":[{k:d[k] for k in ("id","text")} for d in documents],"model":model},ensure_ascii=False,sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def index_ready(documents: list[dict], model: str, path: Path = INDEX_DIR) -> bool:
    try:
        manifest = json.loads((path/"manifest.json").read_text(encoding="utf-8"))
        return bool((path/"vectors.npy").exists() and manifest.get("digest")==hash_documents(documents,model))
    except (OSError, ValueError):
        return False


def ollama_status(url: str = OLLAMA_URL) -> list[str]:
    session = requests.Session()
    session.trust_env = False
    r = session.get(url+"/api/tags",timeout=4)
    r.raise_for_status()
    return [x.get("name","") for x in r.json().get("models",[])]


def embeddings(texts: list[str], model: str, url: str = OLLAMA_URL) -> np.ndarray:
    session = requests.Session()
    session.trust_env = False
    r = session.post(url+"/api/embed",json={"model":model,"input":texts},timeout=300)
    r.raise_for_status()
    arr = np.asarray(r.json()["embeddings"],dtype=np.float32)
    if arr.ndim!=2 or arr.shape[0]!=len(texts):
        raise ValueError("Ollama vratila neocakavany pocet embeddingov.")
    return arr
