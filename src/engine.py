"""Rozhodnutie medzi vysvetlením, údajom o produkte a filtrom."""
from __future__ import annotations
import re
import time
from pathlib import Path
from typing import Any
import truststore
from core import INDEX_DIR, normalized, filter_products, parse_filters
from indexovanie import find_sources
from modely import Evidence, generate, matched_products_summary

truststore.inject_into_ssl()


def merge_conditions(previous: dict[str, Any] | None, current: dict[str, Any]) -> dict[str, Any]:
    """Pre doplňujúce otázky zachová staré limity, ale pomenované limity nahradí."""
    if previous is None:
        return current
    # Pri zmene kategórie nezaťažuj nové produkty limitmi z predošlej kategórie.
    if current.get("category") and previous.get("category") and current["category"] != previous["category"]:
        return current
    merged = dict(previous)
    for key in ("min_price", "max_price", "min_power", "max_power", 'min_battery', 'max_battery', "category"):
        if current.get(key) is not None:
            merged[key] = current[key]
    merged["has_numeric"] = any(merged.get(k) is not None for k in ("min_price", "max_price", "min_power", "max_power", 'min_battery', 'max_battery'))
    return merged


def resolve_products(question: str, products: list[dict]) -> list[dict]:
    """Resolve names before vector search; semantic similarity is not product identity."""
    q = normalized(question)
    q = re.sub(r'\boxv(?:a|u|y|e|ou)\b', 'oxva', q)
    tokens = set(re.findall(r'[a-z0-9]+', q))
    generic = {'pod', 'sada', 'kit', 'cartridge', 'nahradny', 'system', 'elektronicka',
               'cigareta', 'tank', 'mod', 'box', 'na', 'pre', 's', 'a', 'ml', 'ohm'}
    names = {p['id']: set(re.findall(r'[a-z0-9]+', normalized(p['name']))) - generic for p in products}
    brands = {normalized(p['name']).split()[0] for p in products if p.get('is_catalog_product')}
    mentioned = tokens & brands
    identifying = {t for t in tokens if not t.isdigit() and len(t) > 1}
    candidates = [p for p in products if (names[p['id']] & mentioned if mentioned else bool(names[p['id']] & identifying))]
    if re.search(r'cartridg|nahradn\w* pod|\bpod\b.*(?:pasuje|kompatibil)', q):
        candidates = [p for p in candidates if 'Prislusenstvo_k_cigaretam' in p['types']]
    elif re.search(r'cigaret|zariaden', q):
        candidates = [p for p in candidates if 'Elektronicke_cigarety' in p['types']]
    if not candidates:
        return []
    # A brand alone is ambiguous: retain all its candidates instead of inventing a model.
    specific = tokens & set().union(*(names[p['id']] for p in candidates)) - brands
    if not specific:
        return candidates if mentioned else []
    scores = {p['id']: len(names[p['id']] & specific) - .05 * len(names[p['id']] - tokens) for p in candidates}
    best = max(scores.values())
    return [p for p in candidates if scores[p['id']] == best]


def product_sources(question: str, selected: list[dict], documents: list[dict]) -> list[dict]:
    ids = {p['id'] for p in selected}
    records = [d for d in documents if d.get('product_id') in ids]
    facts = [d for d in records if d['kind'] == 'ontologia-produkt']
    pdfs = [d for d in records if d['kind'] == 'pdf']
    ranked = find_sources(question, pdfs, 'tfidf', count=3) if pdfs else []
    return facts + ranked


def topic_sources(question, documents, mode, path):
    """Poradie určí podobnosť a zhoda názvu témy alebo nadpisu."""
    ranked = find_sources(question, documents, mode, count=len(documents), path=path)
    q = re.sub(r'\be[- ]?cigaret\w*','elektronicka cigareta',normalized(question).replace('zahvic','zhavic'))
    q = re.sub(r'\belektronick\w* cigaret\w*','elektronicka cigareta',q)
    def score(d):
        terms = [normalized(t) for t in d['terms'] if t != 'ako funguje']
        hits = sum(bool(re.search(r'\b'+re.escape(t)+(r'\b' if len(t)<4 else ''),q)) for t in terms)
        words = set(re.findall(r'\w+', q)) - set('je co aky ako preco sa v a pri na medzi'.split())
        title = set(re.findall(r'\w+',normalized(d['heading'])))
        focus = 0
        if d['source'].startswith('Info_01') and 'elektronicka cigareta' in q and not re.search('klasic|rozdiel|typy',q):
            focus = 1 if 'batérie' in d['heading'] else 0
        if 'knot' in q and 'knot' in title:
            focus += 1
        if re.search(r'co (je|su).*?(likvid|liquid)|zlozen|baze',q) and 'bazu' in title:
            focus += 1
        if 'odpor' in q and 'vzdy' in title and re.search('nizsi|vyssi|vykon',q):
            focus += 1
        if re.search(r'mies|riedeni|riedit',q) and d['source'].startswith('Info_10'):
            focus = 2 if 'príklad' in d['heading'].lower() or 'mení' in d['heading'] else 1
        if 'odpor' in q and 'odpor' in normalized(d['heading']):
            focus += .45
        if 'zhavic' in q and 'zhavic' in normalized(d['heading']):
            focus += 1 if 'fung' in q else .4
        if 'w' in words and 'mah' in words and {'w','mah'} <= title:
            focus += 1
        return d['score'] + .35 * min(hits,3) + .16 * len(words & title) + focus
    topics = [d for d in ranked if d.get('heading')]
    if not any(normalized(t) in q for d in topics for t in d['terms']):
        return ranked[:4]
    return sorted(topics,key=score,reverse=True)[:3]


def catalog_answer(items, sources, price):
    lines = []
    if len(items)>1:
        lines.append('Otázka zodpovedá viacerým položkám katalógu.')
    for p in items:
        if price:
            value = 'cena v katalógu nie je uvedená' if p['price'] is None else f"{p['price']:.2f} €".replace('.', ',')
        else:
            values = list(p['properties'].get('kompatibilita', []))
            values.extend(r['ciel'] for r in p['relations'] if re.search('kompatibil|pasuje',r['vztah']))
            value = '; '.join(dict.fromkeys(values)) or 'kompatibilita nie je v zázname uvedená'
        number = next(i for i,d in enumerate(sources,1) if d['product_id']==p['id'])
        label = 'Katalógová cena' if price else 'Kompatibilita'
        lines.append(f"**{p['name']}** — {label.lower()}: {value} [ZDROJ {number}].")
    if not items:
        return 'Názov sa nepodarilo priradiť ku katalógu. Doplň presný názov položky alebo model.'
    lines.append('Ceny pochádzajú z uloženej snímky katalógu a môžu sa zmeniť.' if price
                 else 'Kompatibilitu s ďalšími modelmi tieto údaje nepotvrdzujú.')
    return '\n\n'.join(lines)


def build_evidence(question: str, products: list[dict], documents: list[dict], mode: str,
                   previous_conditions=None, context_question="", path: Path = INDEX_DIR):
    start = time.perf_counter()
    q = normalized(question)
    search = (context_question+' '+question).strip()
    cond = merge_conditions(previous_conditions, parse_filters(question))
    items = resolve_products(search, products)
    price = re.search(r'\b(cen(?:a|u|y|ou|e)|stoj\w*|stal\w*)\b',q)
    compatible = re.search('pasuj|pasov|kompatibil',q)
    explain = re.search(r'co (je|su|znamena)|rozdiel|vysvetl|ako fung|na co sluz|preco|ako sa mies',q)
    ontology = re.search(r'ontolog|\brdf\b|\bowl\b|tried',q)
    answer, matches, missing = '', [], 0

    if not ontology and not items and (explain or not (price or cond['has_numeric'])):
        cond = parse_filters('')
        sources = topic_sources(search, documents, mode, path)
    elif cond['has_numeric']:
        matches, missing = filter_products(items or products, cond)
        by_id = {d['product_id']:d for d in documents if d['kind']=='ontologia-produkt'}
        sources = [by_id[p['id']] for p in matches if p['id'] in by_id]
    elif price or (compatible and items):
        sources = product_sources(search, items, documents)
        answer = catalog_answer(items, sources, price)
    elif items:
        sources = product_sources(search, items, documents)
    else:
        sources = find_sources(search, documents, mode, count=4, path=path)
    return Evidence(question, cond, sources, matches, missing, time.perf_counter()-start,
                    no_matches=cond['has_numeric'] and not matches, direct_answer=answer)



def quote_pdf(e, reason, seconds=0.):
    primary = e.sources[0]
    quote = primary['text'].partition('\n')[2] + ' [ZDROJ 1]'
    q = normalized(e.question).replace('zahvic','zhavic')
    for a,b in [('zhavic','odpor'),('zhavic','knot'),('pg','pomer')]:
        if a in q and b in q:
            for i, d in enumerate(e.sources[1:], 2):
                if any(w in normalized(d.get('heading','')) and w not in normalized(primary['heading']) for w in (a,b)):
                    quote += '\n\n' + d['text'].partition('\n')[2] + f' [ZDROJ {i}]'
                    break
            break
    return f'**{reason}**\n\n{quote}', seconds, 'Citácia z PDF'


def chat_answer(e, provider, model, key, history, quotes_only=False):
    if e.conditions.get('has_numeric') or e.direct_answer:
        return e.direct_answer or matched_products_summary(e), 0.0, 'Katalóg a ontológia'
    if not e.sources:
        return 'V podkladoch chýba odpoveď. Skús spresniť pojem alebo názov.', 0.0, 'Vyhľadávanie'
    source = e.sources[0]
    topic = source.get('heading')
    if topic and quotes_only:
        return quote_pdf(e, 'Doslovná citácia z PDF')
    try:
        text, seconds = generate(e,provider,model,api_key=key,history=history)
    except (RuntimeError, OSError):
        if topic:
            return quote_pdf(e, 'Náhradná citácia z PDF. Model nie je dostupný.')
        raise
    if topic:
        if text:
            return text, seconds, 'Vygeneroval model ' + model
        return quote_pdf(e, 'Náhradná citácia z PDF. Odpoveď modelu neprešla kontrolou.', seconds)
    if len(re.findall(r'[.!?](?=\s|$)',text)) >= 2 and not re.search(r"(?i)<think>|let's|the user|we need to",text):
        return text, seconds, model
    return ('Model neposkytol úplnú odpoveď. Pozri si priložený záznam [ZDROJ 1].\n\n'
            + source['text'][:600]), seconds, 'Záznam zo zdroja'
