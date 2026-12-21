"""Chroma-backed persistent index of Langvio results."""

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langvio.search.documents import build_documents, media_id
from langvio.search.frames import FrameHit, FrameIndex

DEFAULT_INDEX_DIR = ".langvio_index"
DEFAULT_COLLECTION = "langvio"

_logger = logging.getLogger(__name__)


@dataclass
class SearchHit:
    """One search result."""

    text: str
    score: float  # cosine similarity, higher is better (about 0..1)
    kind: str  # "summary", "object" or "track"
    media_path: str
    media_type: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def start_sec(self) -> Optional[float]:
        return self.metadata.get("start_sec")

    @property
    def end_sec(self) -> Optional[float]:
        return self.metadata.get("end_sec")


def _import_chromadb():
    try:
        import chromadb  # noqa: WPS433
    except ImportError as exc:
        raise ImportError(
            "Vector search needs ChromaDB. Install it with: "
            'pip install "langvio[search]"'
        ) from exc
    return chromadb


class SearchIndex:
    """
    Persistent vector index over processed images and videos.

    Args:
        path: Directory for the Chroma database. Defaults to the
            ``LANGVIO_SEARCH_DIR`` environment variable, else ``./.langvio_index``.
        collection: Chroma collection name.
        embedding_function: Optional Chroma embedding function. By default Chroma's
            built-in local model is used (downloaded once, no API key needed).
    """

    def __init__(
        self,
        path: Optional[str] = None,
        collection: str = DEFAULT_COLLECTION,
        embedding_function: Any = None,
        frame_embedder: Any = None,
    ):
        chromadb = _import_chromadb()
        self.path = os.path.abspath(
            path or os.environ.get("LANGVIO_SEARCH_DIR") or DEFAULT_INDEX_DIR
        )
        os.makedirs(self.path, exist_ok=True)
        self._client = chromadb.PersistentClient(path=self.path)
        kwargs: Dict[str, Any] = {"metadata": {"hnsw:space": "cosine"}}
        if embedding_function is not None:
            kwargs["embedding_function"] = embedding_function
        self._collection = self._client.get_or_create_collection(collection, **kwargs)
        # Visual vectors of frames live in their own collection (CLIP space).
        self.frames = FrameIndex(self._client, self.path, frame_embedder)

    # ------------------------------------------------------------------ #
    def add_result(self, result: Dict[str, Any]) -> int:
        """Index one ``Pipeline.process()`` result. Returns documents written."""
        docs = build_documents(result)
        if not docs:
            return 0
        self._collection.upsert(
            ids=[d[0] for d in docs],
            documents=[d[1] for d in docs],
            metadatas=[d[2] for d in docs],
        )
        _logger.info("Indexed %d documents for %s", len(docs), result.get("media_path"))
        return len(docs)

    def search_frames(
        self, text: str, n_results: int = 6, media_path: Optional[str] = None
    ) -> List[FrameHit]:
        """Frames that visually match ``text`` (see ``FrameHit``)."""
        if not text or not text.strip():
            raise ValueError("Search text must not be empty")
        return self.frames.search(text, n_results, media_path)

    def search(
        self,
        text: str,
        n_results: int = 5,
        media_type: Optional[str] = None,
        label: Optional[str] = None,
        kind: Optional[str] = None,
        media_path: Optional[str] = None,
        min_score: Optional[float] = None,
    ) -> List[SearchHit]:
        """
        Find indexed content matching a natural-language ``text``.

        Filters narrow the search: ``media_type`` ("image"/"video"), ``label``
        (e.g. "person"), ``kind`` ("summary"/"object"/"track") or ``media_path``.
        ``min_score`` drops weak matches (cosine similarity; about 0.3 is a
        reasonable cut-off with the default embedder).
        """
        if not text or not text.strip():
            raise ValueError("Search text must not be empty")
        total = self._collection.count()
        if total == 0:
            return []

        clauses = []
        if media_type:
            clauses.append({"media_type": media_type})
        if label:
            clauses.append({"label": label})
        if kind:
            clauses.append({"kind": kind})
        if media_path:
            clauses.append({"media_id": media_id(media_path)})
        where = None
        if len(clauses) == 1:
            where = clauses[0]
        elif clauses:
            where = {"$and": clauses}

        res = self._collection.query(
            query_texts=[text],
            n_results=max(1, min(n_results, total)),
            where=where,
        )
        hits = []
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            meta = meta or {}
            if min_score is not None and 1.0 - float(dist) < min_score:
                continue
            hits.append(
                SearchHit(
                    text=doc,
                    score=round(1.0 - float(dist), 4),
                    kind=meta.get("kind", ""),
                    media_path=meta.get("media_path", ""),
                    media_type=meta.get("media_type", ""),
                    metadata=dict(meta),
                )
            )
        return hits

    def count(self) -> int:
        """Number of documents in the index."""
        return self._collection.count()

    def delete_media(self, media_path: str) -> None:
        """Remove everything indexed for one media file."""
        self._collection.delete(where={"media_id": media_id(media_path)})
        self.frames.delete(media_path)

    def clear(self) -> None:
        """Remove every document (the collection itself is kept)."""
        ids = self._collection.get()["ids"]
        if ids:
            self._collection.delete(ids=ids)
        self.frames.delete()
