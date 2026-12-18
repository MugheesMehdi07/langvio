"""Vector search over Langvio results (requires ``pip install "langvio[search]"``)."""

from langvio.search.documents import build_documents
from langvio.search.store import SearchHit, SearchIndex

__all__ = ["SearchIndex", "SearchHit", "build_documents"]
