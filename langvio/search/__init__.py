"""Vector search over Langvio results (requires ``pip install "langvio[search]"``)."""

from langvio.search.documents import build_documents
from langvio.search.frames import ClipEmbedder, FrameHit
from langvio.search.store import SearchHit, SearchIndex

__all__ = [
    "SearchIndex",
    "SearchHit",
    "FrameHit",
    "ClipEmbedder",
    "build_documents",
]
