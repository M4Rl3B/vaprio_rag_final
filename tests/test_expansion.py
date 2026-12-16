from core import load_ontology, corpus_records, parse_filters, filter_products
from engine import build_evidence, merge_conditions

def test_extended_devices_have_provenance():
    g,p,c=load_ontology()
    extension=[x for x in p if x['id'].startswith('EXT_')]
    assert len(extension)==25
    assert all(x['battery'] and x['properties']['zdroj_parametrov'] for x in extension)
    assert sum('Elektronicke_cigarety' in x['types'] for x in p)==38
    assert any(d['source']=='Info_11_Porovnanie.pdf' for d in corpus_records(g,p,c))

def test_joint_power_battery_and_unknowns():
    _,p,_=load_ontology()
    exact=parse_filters('cigareta s vykonom aspon 20w a bateriou 1500mah')
    found,_=filter_products(p,exact)
    assert len(found)==11
    assert all(x['power']>=20 and x['battery']==1500 for x in found)
    minimum=parse_filters('cigareta aspon 20 W a aspon 1500 mAh')
    more,_=filter_products(p,minimum)
    assert len(more)>len(found)
    assert all(x['power']>=20 and x['battery']>=1500 for x in more)
    assert not filter_products(p,parse_filters('cigareta aspon 999 W a aspon 1500 mAh'))[0]

def test_general_semantic_questions_have_evidence(semantic_index):
    g,p,c=load_ontology(); d=corpus_records(g,p,c)
    for question in ['Akú batériu má OXVA NeXLIM 2?', 'Čo je trieda Elektronické cigarety?', 'Ktorý pod je kompatibilný s VapeGear Flow?']:
        evidence=build_evidence(question,p,d,'fastembed',path=semantic_index)
        assert evidence.sources
        assert all(x['source'] for x in evidence.sources)
