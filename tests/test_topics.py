"""Kontrola zdrojov pre celú sadu a krátkych či nedostupných odpovedí."""
import json
import re
import pytest
import engine
import modely
from core import corpus_records, load_ontology

QUESTIONS = [
    "Ako funguje elektronická cigareta?",
    "Čo je pod systém?",
    "Čo je cartridge?",
    "Aký je rozdiel medzi W a mAh?",
    "Čo znamená 1500 mAh?",
    "Čím sa líšia PG a VG?",
    "Čo znamená kompatibilita?",
    "Čo je aerosól?",
    "Ako funguje žhavič a čo znamená jeho odpor?",
    "Ako sa miešajú bázy PG a VG?",
    "Prečo sú niektoré parametre prázdne?"
]

@pytest.fixture(scope="module")
def sample():
    g,p,c = load_ontology()
    return p, corpus_records(g,p,c)


@pytest.mark.parametrize("mode", ["fastembed","tfidf"])
def test_first_source_for_each_topic(mode, sample, request):
    p,docs=sample
    errors=[]
    options = {"path": request.getfixturevalue("semantic_index")} if mode == "fastembed" else {}
    for number,q in enumerate(QUESTIONS,1):
        e=engine.build_evidence(q,p,docs,mode,**options)
        if not e.sources or not e.sources[0]['source'].startswith(f'Info_{number:02d}_'):
            errors.append((q, [d['source'] for d in e.sources]))
    assert not errors


def test_grounding_when_model_fails(sample, monkeypatch):
    def offline(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(modely,'call_model',offline)
    p,docs=sample
    sections=[d for d in docs if d.get('heading')]
    assert len(sections)==44
    for d in sections:
        e=modely.Evidence('test',{},[d],[],0,0.)
        answer,_,label=engine.chat_answer(e,'ollama','x','',[])
        assert 'PDF' in label and '[ZDROJ 1]' in answer
        assert len(re.findall(r'[.!?](?=\s|$)',answer))>=2


def test_short_generation_and_invalid_citation(sample, monkeypatch):
    p,docs=sample
    e=engine.build_evidence('Ako funguje žhavič?',p,docs,'tfidf')
    monkeypatch.setattr(modely,'call_model',lambda *a,**k: ('42',0.1))
    for mode in (True,False):
        answer,_,label=engine.chat_answer(e,'ollama','x','',[],mode)
        assert '[ZDROJ 1]' in answer and '42' not in answer and 'PDF' in label
        assert 'teplo' in answer

def test_two_parts_in_one_question(sample):
    p,docs=sample
    e=engine.build_evidence(QUESTIONS[8],p,docs,'tfidf')
    answer,_,_=engine.chat_answer(e,'ollama','x','',[],quotes_only=True)
    assert 'teplo' in answer and 'odpor' in answer.lower() and answer.count('[ZDROJ')==2

def test_generates_by_default_and_retries_copy(sample, monkeypatch):
    p,docs=sample
    e=engine.build_evidence(QUESTIONS[0],p,docs,'tfidf')
    original=e.sources[0]['text'].partition('\n')[2]
    paraphrase='Batéria dodá energiu žhaviču. Teplo následne umožní vznik aerosólu z kvapaliny.'
    outputs = iter([original, paraphrase])
    def model(messages,*args,**kwargs):
        assert original in messages[-1]['content'] and kwargs['schema']
        return json.dumps(dict(odpoved=next(outputs),zdroje=[1])), 0.25
    monkeypatch.setattr(modely,'call_model',model)
    text,secs,label=engine.chat_answer(e,'ollama','llama3.2:3b','',[])
    assert paraphrase in text and original not in text and '[ZDROJ 1]' in text
    assert secs==0.5 and 'llama3.2:3b' in label
    text,secs,label=engine.chat_answer(e,'ollama','llama3.2:3b','',[],quotes_only=True)
    assert original in text and secs==0 and 'PDF' in label


@pytest.mark.parametrize('bad,ids',[
    ('Chýba druhá veta.',[1]), ('Prvá veta. Druhá veta.',[7]),
    ('Hodnota je 98765 W. Druhá veta.',[1]), ('Prvá veta. Druhá veta.',[])])
def test_unverified_generation_is_marked(sample, monkeypatch,bad,ids):
    p,docs=sample
    e=engine.build_evidence(QUESTIONS[0],p,docs,'tfidf')
    monkeypatch.setattr(modely,'call_model',lambda *a,**k: (json.dumps(dict(odpoved=bad,zdroje=ids)),.1))
    text,secs,label=engine.chat_answer(e,'ollama','x','',[])
    assert 'Náhradná citácia' in text and bad not in text and secs==.2

def test_reversed_viscosity_and_followup(sample):
    p,docs=sample
    e=engine.build_evidence(QUESTIONS[5],p,docs,'tfidf')
    with pytest.raises(ValueError,match='viskozity'):
        modely.check_explanation(json.dumps(dict(odpoved='PG má vyššiu viskozitu ako VG. Má iné vlastnosti.',zdroje=[1,2,3])),e.sources)
    first=engine.build_evidence('Zariadenie aspoň 30 W do 40 €',p,docs,'tfidf')
    second=engine.build_evidence('A do 30 €?',p,docs,'tfidf',first.conditions,first.question)
    assert len(first.matches)==3 and len(second.matches)==2
