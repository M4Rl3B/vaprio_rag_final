"""Pri čistom stiahnutí projektu vytvorí testovací index mimo zdrojového kódu."""
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from core import INDEX_DIR, corpus_records, load_ontology
from indexovanie import is_index_ready, create_index


@pytest.fixture(scope="session")
def semantic_index(tmp_path_factory):
    documents = corpus_records(*load_ontology())
    if is_index_ready(documents, "fastembed"):
        return INDEX_DIR
    path = tmp_path_factory.mktemp("fastembed")
    create_index(documents, "fastembed", path=path)
    return path
