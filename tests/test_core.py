from core import (load_ontology, corpus_records, parse_filters, filter_products, hash_documents, normalized)


def test_real_ontology():
    g, products, classes=load_ontology()
    assert len(g)>1000
    assert len(products)==55
    assert len(classes)==45
    assert any(p['id']=='VapeGear_Flow_Pod' for p in products)


def test_rag_records_include_relation():
    g,p,c=load_ontology()
    docs=corpus_records(g,p,c)
    assert len(docs)>=45+25
    match=[d for d in docs if d.get('product_id')=='VapeGear_Flow_Pod'][0]
    assert 'nahradny pod' in normalized(match['text']) or 'pod' in normalized(match['text'])


def test_limits():
    a=parse_filters('Hladam elektronicku cigaretu s vykonom aspon 30 W do 40 €')
    assert a['min_power']==30
    assert a['max_price']==40
    assert a['category']=='Elektronicke_cigarety'


def test_grounded_numeric_results():
    g,p,c=load_ontology()
    results, missing = filter_products(p,parse_filters('cigaretu aspon 30 W do 40 eur'))
    ids={x['id'] for x in results}
    assert ids=={'Uwell_Caliburn_G4_Classic', 'VapeGear_Flow_Pod', 'Vaprio_Jet_Pod_sada'}
    assert all(x['price']<=40 and x['power']>=30 for x in results)


def test_prices_and_internal_parts_are_separated():
    _,products,_=load_ontology()
    active=[p for p in products if p['is_catalog_product'] and not p['id'].startswith(('EXT_', 'PDF_'))]
    assert len(active)==22
    assert all(p['price'] is not None and p['product_url'].startswith('https://www.vaprio.sk/') for p in active)
    assert len([p for p in products if not p['is_catalog_product']])==3
    assert all(p['price'] is None for p in products if not p['is_catalog_product'])


def test_nicotine_only_on_liquid_individuals():
    _,products,_=load_ontology()
    for p in products:
        if p['id'] in ('Elf_Bar_1000_Strawberry_Ice','X4_Bar_Pink_Lemonade'):
            assert 'koncentracia_nikotinu_mg_ml' not in p['properties']
    liquid = next(p for p in products if p['id']=='Napln_v_Elf_Bar_1000_Strawberry_Ice')
    assert liquid['properties']['koncentracia_nikotinu_mg_ml']==['20']

def test_exact_filtering():
    products=[{'id':'ok','name':'OK','price':35,'power':40,'types':['Elektronicke_cigarety']},
              {'id':'expensive','name':'exp','price':50,'power':40,'types':['Elektronicke_cigarety']},
              {'id':'weak','name':'weak','price':30,'power':10,'types':['Elektronicke_cigarety']},
              {'id':'missing','name':'unknown','price':None,'power':40,'types':['Elektronicke_cigarety']}]
    result,missing=filter_products(products,parse_filters('cigaretu aspon 30 W do 40 €'))
    assert [x['id'] for x in result]==['ok']
    assert missing==1


def test_pdf_is_indexed():
    g,p,c=load_ontology()
    docs=corpus_records(g,p,c)
    pdfs=[d for d in docs if d['kind']=='pdf']
    assert len(pdfs)>=5
    assert all(d['page']>=1 and d['source'].endswith('.pdf') for d in pdfs)
