# Vaprio RAG

Školský projekt v Pythone a Streamlite spája ontológiu RDF/OWL, katalóg a 11 tematických PDF. Pri otázkach na pojmy model vytvorí vysvetlenie z vyhľadaných odsekov. Ceny, kompatibilitu a číselné filtre vyhodnocuje aplikácia priamo podľa údajov v katalógu. Ceny sú historické a vzorka nepokrýva celý trh.

[Dokumentácia s obrázkami, popisom kódu a ukážkou na obhajobu](dokumentacia/Dokumentacia_RAG_Vaprio.docx)

## Spustenie vo Windows

Potrebujete 64-bitový Python s príkazom `py` a [Ollamu](https://ollama.com/download). Projekt je otestovaný s Pythonom 3.10.11. Pri prvej inštalácii treba internet a miesto na model aj knižnice.

1. Stiahnite alebo naklonujte projekt do zapisovateľného priečinka. Ak máte ZIP, najprv ho rozbaľte.
2. Spustite Ollamu a raz otvorte `instalacia/Pripravit_Ollama.bat`. Skript stiahne predvolený model `qwen3:4b`. Ďalší model možno pridať príkazom `ollama pull llama3.2:3b`.
3. Otvorte `Spustit_aplikaciu.bat`. Pri prvom štarte vytvorí prostredie a nainštaluje knižnice. Keď server odpovie, otvorí sa [lokálna aplikácia](http://127.0.0.1:8501).
4. V bočnom paneli zvoľte **Ollama** a model. Na generovanie nechajte **Iba citácie z PDF** vypnuté. Lokálna prevádzka nevyžaduje API kľúč.
5. Pre sémantické vyhľadávanie zvoľte **FastEmbed** a kliknite na **Vytvoriť / aktualizovať RAG index**. Pri prvom použití sa stiahne aj model na tvorbu vektorov. Kým index chýba, aplikácia používa textové vyhľadávanie TF-IDF. Po úprave dát index obnovte.

Pri ďalšom spustení stačí krok 3. V chate možno model zmeniť v bočnom paneli. Nastavenie sa použije na nasledujúcu otázku. Pri nedostupnom modeli alebo po dvoch nevyhovujúcich pokusoch sa pri tematickej otázke zobrazí označená náhradná citácia. Vždy skontrolujte aj rozbalené zdroje.

## Ručné spustenie a testy

V hlavnom priečinku projektu spustite v PowerShelli nasledujúce príkazy. Prvé dva môžete preskočiť, ak už prebehla inštalácia cez BAT.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r instalacia/requirements.txt
.\.venv\Scripts\python.exe -m streamlit run src/app.py --server.address 127.0.0.1
```

Ručne spustený server ukončíte cez Ctrl+C. Automatické testy spustíte v ďalšom okne príkazom `.\.venv\Scripts\python.exe -m pytest -q`. Testy modelových volaní používajú simulované odpovede. Sémantické testy potrebujú FastEmbed a pri chýbajúcom indexe vytvoria dočasný index.

## Ukážkové otázky

- „Čo znamená 1500 mAh?“ Vysvetlenie významu jednotky a odkaz na PDF.
- „Prečo sú niektoré parametre prázdne?“ Rozlíšenie neznámej hodnoty a nuly.
- „Zariadenie aspoň 30 W do 40 €.“ V priloženej vzorke vyhovujú tri záznamy. Po doplnení „A do 30 €?“ zostanú dva.
- „Ktorý náhradný pod pasuje do VapeGear Flow?“ Overenie väzby v katalógu.

## Súbory projektu

| Súbor alebo priečinok | Úloha |
| --- | --- |
| [src/](src/) | Zdrojový kód. Vstupný súbor `app.py` vytvára rozhranie Streamlitu a `spustit.py` riadi spustenie vo Windows. |
| [data/](data/) | Ontológia `ontologia.rdf`, rozšírenia TTL, katalóg CSV, témy, mapy strán a [11 PDF](data/pdf/) |
| [dokumentacia/](dokumentacia/) | Dokumentácia vo Worde s obrázkami a ukážkami na obhajobu |
| [instalacia/](instalacia/) | Zoznam knižníc a príprava modelu pre Ollamu |
| [tests/](tests/) | Automatické testy údajov, vyhľadávania, odpovedí a rozhrania |

V priečinku `src/` nájdete aj `rozhranie.py` pre ovládacie prvky, `core.py` a `engine.py` pre dáta a spracovanie otázok, `indexovanie.py` pre vyhľadávanie a `modely.py` pre komunikáciu s modelmi. Po zmene údajov obnovíte PDF a mapy príkazom `.\.venv\Scripts\python.exe src/priprav_pdf.py`. Skript používa písma Windowsu.

Groq je voliteľná cloudová služba. Pri jej použití sa otázka a vybrané podklady odošlú poskytovateľovi. Kľúč zadajte výlučne do skrytého poľa alebo cez lokálnu premennú prostredia `GROQ_API_KEY`. Kľúče, váhy modelov, vektorový index a virtuálne prostredie nepatria do repozitára.
