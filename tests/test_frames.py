"""Frame vectors: stored while reading, retrieved for Qwen."""

from unittest.mock import MagicMock

import pytest
from PIL import Image

pytest.importorskip("chromadb")

from langvio.core.pipeline import Pipeline  # noqa: E402
from langvio.search import SearchIndex  # noqa: E402
from langvio.search.frames import FrameSink  # noqa: E402


class ColorEmbedder:
    """Deterministic stand-in for CLIP: red-ness and blue-ness."""

    def embed_images(self, images):
        return [self._vec(*image.getpixel((0, 0))) for image in images]

    def embed_text(self, text):
        return self._vec(255 * ("red" in text), 0, 255 * ("blue" in text))

    @staticmethod
    def _vec(r, g, b):
        return [r / 255 + 0.01, g / 255 + 0.01, b / 255 + 0.01]


def _image(color):
    return Image.new("RGB", (32, 32), color)


@pytest.fixture
def index(tmp_path):
    return SearchIndex(str(tmp_path / "idx"), frame_embedder=ColorEmbedder())


def _fill(index, media="clip.mp4"):
    sink = FrameSink(index.frames, media, "video")
    for i, color in enumerate(["blue", "red", "blue"]):
        sink.add(i * 10, float(i), _image(color))
    sink.flush()
    return sink


def test_frames_are_stored_and_retrieved(index):
    sink = _fill(index)
    assert sink.stored == index.frames.count() == 3
    best = index.search_frames("a red thing", 1)[0]
    assert (best.frame_id, best.timestamp) == (10, 1.0)
    assert Image.open(best.image_path).size == (32, 32)
    assert sink.top_frame_ids("red", 1) == [10]


def test_reprocessing_replaces_and_delete_removes(index):
    _fill(index)
    _fill(index)
    assert index.frames.count() == 3
    index.delete_media("clip.mp4")
    assert index.frames.count() == 0
    assert index.search_frames("red") == []


def test_embedding_failure_does_not_stop_analysis(index):
    index.frames.embedder = MagicMock()
    index.frames.embedder.embed_images.side_effect = RuntimeError("no model")
    sink = _fill(index)
    assert sink.stored == 0
    assert sink.top_frame_ids("red", 1) == []


def test_ask_shows_retrieved_frames_to_the_model(index, tmp_path):
    _fill(index)
    pipeline = Pipeline()
    pipeline.search_index = index
    processor = MagicMock()
    processor.answer_from_frames.return_value = "yes, at 1.0s"
    pipeline.processor_manager.vision_processor = processor

    result = pipeline.ask("is there something red?", n_frames=1)

    assert result["answer"] == "yes, at 1.0s"
    hits = processor.answer_from_frames.call_args[0][1]
    assert [h.frame_id for h in hits] == [10]
