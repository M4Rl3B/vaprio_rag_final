"""Spustenie Vaprio vo Windows. Prehliadač otvoríme až po odpovedi Streamlitu."""
import argparse
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler
import webbrowser

SRC = Path(__file__).resolve().parent
RUNTIME = SRC.parent / ".runtime"
HTTP = build_opener(ProxyHandler({}))


def ready(url, expected=None):
    try:
        with HTTP.open(url, timeout=2) as response:
            return response.status == 200 and (expected is None or response.read(32).strip() == expected)
    except OSError:
        return False


def launch(port, browser):
    url = f"http://127.0.0.1:{port}"
    health = url + "/_stcore/health"
    # Zámok sa uvoľní aj po páde spúšťača. Dvojklik nespustí dva servery.
    RUNTIME.mkdir(exist_ok=True)
    with (RUNTIME / f".start-{port}.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            print("Aplikácia sa už spúšťa.")
            return
        print("Vaprio RAG – kontrolujem lokálne služby…", flush=True)
        ollama = Path(os.environ["LOCALAPPDATA"]) / "Programs/Ollama/ollama.exe"
        if not ready("http://127.0.0.1:11434/api/tags") and ollama.is_file():
            subprocess.Popen([str(ollama), "serve"], creationflags=subprocess.CREATE_NO_WINDOW,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not ready(health, b"ok"):
            print("Prvý štart môže trvať aj minútu. Počkajte, prosím.", flush=True)
            log = RUNTIME / f"streamlit-{port}.log"
            with log.open("ab") as out:
                server = subprocess.Popen(
                    [sys.executable, "-m", "streamlit", "run", "app.py", "--server.address", "127.0.0.1",
                     "--server.port", str(port), "--server.headless", "true", "--browser.gatherUsageStats", "false"],
                    cwd=SRC, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW)
            deadline = time.monotonic() + 180
            while not ready(health, b"ok"):
                if server.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"Server neodpovedá. Podrobnosti nájdete v súbore {log}")
                time.sleep(0.5)
        print(f"Aplikácia je pripravená na {url}", flush=True)
        if browser and not webbrowser.open(url):
            raise RuntimeError(f"Otvorte v prehliadači adresu {url}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        launch(args.port, not args.no_browser)
    except Exception as exc:
        print(f"Chyba pri spúšťaní Vaprio RAG. {exc}")
        if not args.no_browser and sys.stdin.isatty():
            input("Stlačte Enter na ukončenie.")
        sys.exit(1)
