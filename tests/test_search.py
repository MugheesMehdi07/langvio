"""Tests for vector search (ChromaDB). Uses an offline fake embedder."""

import hashlib
import re

import pytest

pytest.importorskip("chromadb")

from langvio.search import SearchIndex, build_documents  # noqa: E402

DIM = 64


class BagOfWordsEmbedding:
    """Deterministic, offline embedding: hashed bag of words."""

    def __init__(self):
        pass

    @staticmethod
    def name():
        return "langvio-test-bow"

    def __call__(self, input):  # noqa: A002 - chroma's signature
        out = []
        for text in input:
            vec = [0.0] * DIM
            for word in re.findall(r"[a-z]+", text.lower()):
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
            out.append(vec)
        return out

    def embed_query(self, input):  # noqa: A002
        return self(input)

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return BagOfWordsEmbedding()

    def is_legacy(self):
        return False


IMAGE_RESULT = {
    "query": "find cars",
    "media_path": "street.jpg",
    "media_type": "image",
    "explanation": "There are two cars parked on a quiet street.",
    "detections": {
        "objects": [
            {
                "id": "a",
                "label": "car",
                "color": "red",
                "size": "large",
                "position": "left",
            },
            {"id": "b", "label": "car", "color": "blue", "position": "right"},
        ],
        "summary": {"scene_description": "A quiet residential street."},
    },
}

VIDEO_RESULT = {
    "query": "who walks by",
    "media_path": "park.mp4",
    "media_type": "video",
    "explanation": "A person in a yellow jacket walks across the park.",
    "detections": {
        "metadata": {"fps": 25.0},
        "frame_detections": {
            "0": [
                {
                    "label": "person",
                    "track_id": 1,
                    "attributes": {"color": "yellow", "size": "medium"},
                }
            ],
            "25": [
                {"label": "person", "track_id": 1, "attributes": {"color": "yellow"}}
            ],
        },
        "tracks": [
            {"track_id": 1, "class_name": "person", "first_seen": 0, "last_seen": 125},
        ],
        "summary": {
            "scene_description": "A sunny park.",
            "counting_analysis": {"estimated_objects": {"person": 1}},
            "object_analysis": {
                "object_characteristics": {"person": {"movement_behavior": "moving"}}
            },
        },
    },
}


@pytest.fixture
def index(tmp_path):
    return SearchIndex(str(tmp_path / "idx"), embedding_function=BagOfWordsEmbedding())


def test_build_documents_image():
    docs = build_documents(IMAGE_RESULT)
    kinds = [d[2]["kind"] for d in docs]
    assert kinds == ["summary", "object", "object"]
    assert "red" in docs[1][1] and "car" in docs[1][1]
    assert "2 cars" in docs[0][1]
    assert all(v is not None for d in docs for v in d[2].values())


def test_build_documents_video_has_time_range():
    docs = build_documents(VIDEO_RESULT)
    track = [d for d in docs if d[2]["kind"] == "track"][0]
    assert track[2]["start_sec"] == 0.0 and track[2]["end_sec"] == 5.0
    assert "yellow" in track[1] and "moving" in track[1]


def test_build_documents_empty_result():
    assert build_documents({"media_path": "x.jpg", "media_type": "image"}) == []


def test_failed_results_are_not_indexed(index):
    failed_explanation = dict(
        IMAGE_RESULT, explanation="Error: LLM processor initialization failed."
    )
    failed_detection = dict(IMAGE_RESULT, detections={"objects": [], "error": "boom"})
    assert build_documents(failed_explanation) == []
    for msg in (
        "Error analyzing the media: Qwen API request failed: HTTP 402",
        "Error generating explanation: No valid response from LLM",
    ):
        assert build_documents(dict(IMAGE_RESULT, explanation=msg)) == []
    assert index.add_result(failed_detection) == 0
    assert index.count() == 0


def test_add_and_search(index):
    assert index.add_result(IMAGE_RESULT) == 3
    assert index.add_result(VIDEO_RESULT) == 2
    assert index.count() == 5

    hits = index.search("yellow jacket person", n_results=1)
    assert hits[0].media_type == "video"

    hits = index.search("red car", n_results=1, kind="object")
    assert hits[0].kind == "object" and "red" in hits[0].text
    assert hits[0].media_path.endswith("street.jpg")


def test_filters(index):
    index.add_result(IMAGE_RESULT)
    index.add_result(VIDEO_RESULT)
    assert {h.media_type for h in index.search("street", media_type="image")} == {
        "image"
    }
    hits = index.search("anything", label="person", media_type="video")
    assert hits and all(h.metadata["label"] == "person" for h in hits)
    track = index.search("person", kind="track")[0]
    assert track.start_sec == 0.0 and track.end_sec == 5.0


def test_reindex_is_idempotent_and_delete(index):
    index.add_result(IMAGE_RESULT)
    index.add_result(IMAGE_RESULT)
    assert index.count() == 3
    index.delete_media("street.jpg")
    assert index.count() == 0


def test_persists_across_instances(tmp_path):
    path = str(tmp_path / "idx")
    SearchIndex(path, embedding_function=BagOfWordsEmbedding()).add_result(IMAGE_RESULT)
    again = SearchIndex(path, embedding_function=BagOfWordsEmbedding())
    assert again.count() == 3


def test_empty_index_and_empty_query(index):
    assert index.search("anything") == []
    index.add_result(IMAGE_RESULT)
    with pytest.raises(ValueError):
        index.search("   ")


def test_clear(index):
    index.add_result(IMAGE_RESULT)
    index.clear()
    assert index.count() == 0


def test_min_score_filters_weak_hits(index):
    index.add_result(IMAGE_RESULT)
    everything = index.search("spaceship galaxy")
    assert everything  # nearest neighbours are always returned
    assert index.search("spaceship galaxy", min_score=0.5) == []
    assert index.search("red car", min_score=0.3)


def test_attribute_underscores_removed():
    docs = build_documents(
        dict(
            IMAGE_RESULT,
            detections={"objects": [{"label": "person", "color": "dark_gray"}]},
        )
    )
    assert "dark gray" in docs[1][1] and "_" not in docs[1][1]


def test_search_media_survives_subpackage_import(tmp_path, monkeypatch):
    import langvio

    monkeypatch.setenv("LANGVIO_SEARCH_DIR", str(tmp_path / "idx"))
    for _ in range(2):  # used to break on the second call
        assert langvio.search_media("anything") == []
    import langvio.search  # noqa: F401

    assert callable(langvio.search_media)
