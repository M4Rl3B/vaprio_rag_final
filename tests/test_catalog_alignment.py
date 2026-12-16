import json
import pytest
from pypdf import PdfReader
from core import DATA, PDF_DIR, load_ontology, corpus_records
from engine import build_evidence, generate, resolve_products


@pytest.fixture(scope='module')
def catalog():
    g, p, c = load_ontology()
    return p, corpus_records(g, p, c)


@pytest.mark.parametrize('question', ['kolko stoji cartridge na oxvu?', 'Aká je cena OXVA Xlim CL?', 'Koľko stojí náhradný pod OXVA?'])
def test_oxva_price_not_resistance_or_other_brand(catalog, question):
    products, docs = catalog
    e = build_evidence(question, products, docs, 'fastembed')
    text, seconds = generate(e, 'ollama', 'not-installed')
    assert '4,60 €' in text
    assert seconds == 0
    assert {s['product_id'] for s in e.sources} == {'OXVA_Xlim_CL_nahradny_pod'}
    assert any(s['kind'] == 'pdf' for s in e.sources)


def test_unknown_price_is_not_borrowed(catalog):
    p, d = catalog
    e = build_evidence('Koľko stojí Vaporesso XROS 5 Mini?', p, d, 'tfidf')
    assert 'cena v katalógu nie je uvedená' in e.direct_answer
    assert {s['product_id'] for s in e.sources} == {'PDF_Vaporesso_XROS_5_Mini'}
    e = build_evidence('Koľko stojí ZZZUnknown?', p, d, 'tfidf')
    assert not e.sources and 'presný názov' in e.direct_answer


def test_multiple_brand_matches_and_other_price(catalog):
    p, d = catalog
    e = build_evidence('Koľko stojí OXVA?', p, d, 'tfidf')
    assert 'viacerým položkám' in e.direct_answer
    e = build_evidence('Koľko stojí cartridge VapeGear Flow?', p, d, 'tfidf')
    assert '2,80 €' in e.direct_answer
    assert '4,60' not in e.direct_answer


def test_pdf_mapping_and_all_exported_values(catalog):
    p, docs = catalog
    mapping = json.loads((DATA / 'pdf_catalog_map.json').read_text(encoding='utf-8'))
    assert set(mapping) == {x.name for x in PDF_DIR.glob('*.pdf')}
    by_id = {x['id']: x for x in p}
    seen = set()
    for filename in ['Info_10_Miesanie.pdf', 'Info_11_Porovnanie.pdf']:
        pages = PdfReader(PDF_DIR / filename).pages
        for page_no, product_id in mapping[filename].items():
            text = ''.join(pages[int(page_no)-1].extract_text().split())
            record = by_id[product_id]
            assert ''.join(record['name'].split()) in text
            for values in record['properties'].values():
                for value in values:
                    assert ''.join(value.split()) in text
            seen.add(product_id)
    assert seen == set(by_id)
    assert all(x['product_id'] in by_id for x in docs if x['kind'] == 'pdf' and x['page']>1)


def test_named_general_question_excludes_unrelated_manuals(catalog):
    p, d = catalog
    e = build_evidence('Aké odpory má cartridge na oxvu?', p, d, 'tfidf')
    assert {s['product_id'] for s in e.sources} == {'OXVA_Xlim_CL_nahradny_pod'}
    assert not resolve_products('cartridge do 3 eur', p)


def test_streamlit_price_end_to_end():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(DATA.parent / 'src' / 'app.py'), default_timeout=45).run()
    app.chat_input[0].set_value('kolko stoji cartridge na oxvu?').run()
    assert not app.exception
    assert '4,60 €' in app.session_state['history'][-1]['text']
