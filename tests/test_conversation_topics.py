from pathlib import Path
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from core import DATA

def test_filling_then_example_compatibility_and_new_topic():
    calls=[]
    def fake_generate(e, provider, model, **kwargs):
        calls.append(kwargs.get('history'))
        return 'Predchádzajúca odpoveď o plnení.', 0.1
    with patch('engine.generate', side_effect=fake_generate):
        app=AppTest.from_file(str(DATA.parent/'src'/'app.py'),default_timeout=45).run()
        app.chat_input[0].set_value('ako sa plni xros').run()
        app.chat_input[0].set_value('Ktorý náhradný pod pasuje do VapeGear Flow?').run()
        answer=app.session_state['history'][-1]
        assert 'VapeGear Flow' in answer['text'] and '0,6' in answer['text']
        assert 'plnení' not in answer['text']
        assert all(s['product_id']=='VapeGear_Flow_nahradny_pod_06' for s in answer['sources'])
        app.chat_input[0].set_value('Aké odpory má cartridge OXVA?').run()
        assert not app.exception
        assert calls == [[], []]
