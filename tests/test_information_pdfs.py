from core import PDF_DIR, load_ontology, corpus_records, parse_filters, filter_products
from engine import find_sources

def test_eleven_information_pdfs_and_no_manuals():
    g,p,c=load_ontology(); d=corpus_records(g,p,c)
    names={f.name for f in PDF_DIR.glob('*.pdf')}
    assert len(names)==11
    assert len([n for n in names if n.startswith('Info_')])==11
    assert 'Artery_AK47.pdf' not in names
    assert not names & {'Pojmy_a_jednotky.pdf','Struktura_ontologie.pdf','Interpretacia_udajov.pdf'}
    assert {x['source'] for x in d if x['kind']=='pdf'}==names
    assert len([x for x in p if x['name']=='Vaporesso XROS 5'])==1

def test_unknown_and_conflicting_parameters():
    _,p,_=load_ontology()
    mini=next(x for x in p if x['id']=='PDF_Vaporesso_XROS_5_Mini')
    assert mini['power'] is None
    assert mini not in filter_products(p,parse_filters('cigareta aspon 20 W'))[0]
    boost=next(x for x in p if x['id']=='PDF_GeekVape_Aegis_Boost')
    assert 'objem_ml' not in boost['properties']

def test_information_pdfs_are_searchable():
    g,p,c=load_ontology(); docs=[x for x in corpus_records(g,p,c) if x['kind']=='pdf']
    for q,name in [('Čo znamená kapacita batérie mAh','Info_05_Bateria.pdf'),('Aký je rozdiel medzi W V a ohm','Info_04_Jednotky.pdf')]:
        assert any(x['source']==name for x in find_sources(q,docs,'tfidf',count=4))
