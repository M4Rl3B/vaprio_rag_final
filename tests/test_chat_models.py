from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from core import DATA


def test_chat_model_selection():
    models = ["qwen3:4b", "llama3.2:3b"]
    with patch("rozhranie.ollama_status", return_value=models), patch("engine.generate") as generate:
        generate.return_value = ("Toto je testovacia odpoveď. Používa podklady z PDF.", 0.1)
        app = AppTest.from_file(str(DATA.parent / "src" / "app.py"), default_timeout=90).run()
        assert [tab.label for tab in app.tabs] == ["Otázky a vysvetlenia", "Katalóg", "Ako funguje RAG", "PDF podklady"]
        assert app.selectbox[0].value == models[0]
        app.selectbox[1].select("Textové — TF-IDF (bez sťahovania modelu)").run()
        for model in reversed(models):
            app.selectbox[0].select(model).run()
            app.chat_input[0].set_value("Čo znamená 1500 mAh?").run()
            assert not app.exception
            assert generate.call_args.args[2] == model
            assert model in app.session_state["history"][-1]["model"]
