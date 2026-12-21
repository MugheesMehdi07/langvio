"""
Visual frame index: CLIP vectors of video keyframes and images, stored in Chroma.

Frames are embedded while the video is being read. Text queries are embedded
with the matching CLIP text model, so a question retrieves the frames that look
like it, and those frames are then shown to Qwen-VL.
"""

import logging
import os
from dataclasses import dataclass
from typing import Any, List, Optional

from PIL import Image

from langvio.search.documents import media_id

FRAME_COLLECTION = "langvio_frames"
_BATCH = 8

_logger = logging.getLogger(__name__)


@dataclass
class FrameHit:
    """One retrieved frame."""

    score: float  # CLIP cosine similarity (text to image, typically 0.2-0.35)
    media_path: str
    media_type: str
    frame_id: int
    timestamp: Optional[float]  # seconds; None for still images
    image_path: str  # saved JPEG of the frame


class ClipEmbedder:
    """Local CLIP (ViT-B/32, ONNX) image and text embeddings via ``fastembed``."""

    IMAGE_MODEL = "Qdrant/clip-ViT-B-32-vision"
    TEXT_MODEL = "Qdrant/clip-ViT-B-32-text"

    def __init__(self) -> None:
        self._image_model: Any = None
        self._text_model: Any = None

    @staticmethod
    def _cache_dir() -> str:
        return os.environ.get("FASTEMBED_CACHE_PATH") or os.path.join(
            os.path.expanduser("~"), ".cache", "langvio", "clip"
        )

    def embed_images(self, images: List[Image.Image]) -> List[List[float]]:
        if self._image_model is None:
            from fastembed import ImageEmbedding

            self._image_model = ImageEmbedding(
                self.IMAGE_MODEL, cache_dir=self._cache_dir()
            )
        return [v.tolist() for v in self._image_model.embed(images)]

    def embed_text(self, text: str) -> List[float]:
        if self._text_model is None:
            from fastembed import TextEmbedding

            self._text_model = TextEmbedding(
                self.TEXT_MODEL, cache_dir=self._cache_dir()
            )
        return next(iter(self._text_model.embed([text]))).tolist()


class FrameIndex:
    """Chroma collection of frame vectors, with the frames saved as JPEGs."""

    def __init__(self, client: Any, path: str, embedder: Any = None):
        self._collection = client.get_or_create_collection(
            FRAME_COLLECTION, metadata={"hnsw:space": "cosine"}
        )
        self._dir = os.path.join(path, "frames")
        self.embedder = embedder or ClipEmbedder()

    def add(self, media_path: str, media_type: str, frames: List[tuple]) -> int:
        """Embed and store ``(frame_id, timestamp, image)`` tuples."""
        if not frames:
            return 0
        mid = media_id(media_path)
        folder = os.path.join(self._dir, mid)
        os.makedirs(folder, exist_ok=True)

        vectors = self.embedder.embed_images([image for _, _, image in frames])
        ids, metadatas = [], []
        for frame_id, timestamp, image in frames:
            image_path = os.path.join(folder, f"{frame_id}.jpg")
            image.save(image_path, "JPEG", quality=85)
            meta = {
                "media_id": mid,
                "media_path": os.path.abspath(media_path),
                "media_type": media_type,
                "frame_id": int(frame_id),
                "image_path": image_path,
            }
            if timestamp is not None:
                meta["timestamp"] = round(float(timestamp), 2)
            ids.append(f"{mid}:frame:{frame_id}")
            metadatas.append(meta)
        self._collection.upsert(ids=ids, embeddings=vectors, metadatas=metadatas)
        return len(ids)

    def search(
        self, text: str, n_results: int = 6, media_path: Optional[str] = None
    ) -> List[FrameHit]:
        """Frames that best match ``text``, most similar first."""
        total = self._collection.count()
        if total == 0:
            return []
        res = self._collection.query(
            query_embeddings=[self.embedder.embed_text(text)],
            n_results=max(1, min(n_results, total)),
            where={"media_id": media_id(media_path)} if media_path else None,
        )
        return [
            FrameHit(
                score=round(1.0 - float(dist), 4),
                media_path=meta["media_path"],
                media_type=meta["media_type"],
                frame_id=meta["frame_id"],
                timestamp=meta.get("timestamp"),
                image_path=meta["image_path"],
            )
            for meta, dist in zip(res["metadatas"][0], res["distances"][0])
        ]

    def count(self) -> int:
        return self._collection.count()

    def delete(self, media_path: Optional[str] = None) -> None:
        """Remove the frames of one media file, or all frames."""
        where = {"media_id": media_id(media_path)} if media_path else None
        found = self._collection.get(where=where)
        for meta in found["metadatas"]:
            if os.path.exists(meta["image_path"]):
                os.remove(meta["image_path"])
        if found["ids"]:
            self._collection.delete(ids=found["ids"])


class FrameSink:
    """
    Receives one media file's frames as they are read.

    Indexing problems are logged and disable the sink; they never stop analysis.
    """

    def __init__(self, index: FrameIndex, media_path: str, media_type: str):
        self.index = index
        self.media_path = media_path
        self.media_type = media_type
        self._pending: List[tuple] = []
        self._ok = True
        self.stored = 0
        self._guard(lambda: index.delete(media_path))  # drop a previous run

    def _guard(self, action: Any, default: Any = None) -> Any:
        if not self._ok:
            return default
        try:
            return action()
        except Exception as e:
            self._ok = False
            _logger.warning(f"Frame indexing disabled for this run: {e}")
            return default

    def add(
        self, frame_id: int, timestamp: Optional[float], image: Image.Image
    ) -> None:
        self._pending.append((frame_id, timestamp, image))
        if len(self._pending) >= _BATCH:
            self.flush()

    def flush(self) -> None:
        batch, self._pending = self._pending, []
        added = self._guard(
            lambda: self.index.add(self.media_path, self.media_type, batch), 0
        )
        self.stored += added or 0

    def top_frame_ids(self, text: str, n: int) -> List[int]:
        """Ids of this media's frames that best match ``text``."""
        hits = self._guard(
            lambda: self.index.search(text, n, media_path=self.media_path), []
        )
        return [h.frame_id for h in hits]
