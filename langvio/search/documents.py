"""
Turn a ``Pipeline.process()`` result into searchable text documents.

One result produces:

* one ``summary`` document (query, explanation, scene description, counts),
* one ``object`` document per detected object (images), or
* one ``track`` document per tracked object (videos).

Each document is ``(doc_id, text, metadata)``. Metadata values are scalars
only (a Chroma requirement); ``None`` values are dropped.
"""

import hashlib
import os
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

Document = Tuple[str, str, Dict[str, Any]]

# Cap per media so one crowded video can't flood the index.
MAX_ITEM_DOCS = 200


def media_id(media_path: str) -> str:
    """Stable short id for a media file (based on its absolute path)."""
    return hashlib.sha1(os.path.abspath(media_path).encode("utf-8")).hexdigest()[:12]


def _clean(meta: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in meta.items() if v is not None and v != ""}


def _plural(label: str, n: int) -> str:
    if n == 1:
        return label
    if label == "person":
        return "people"
    return label if label.endswith("s") else f"{label}s"


def _describe(label: str, attrs: Dict[str, Any]) -> str:
    """'large red car on the left' from an attribute dict."""
    color = attrs.get("color")
    size = attrs.get("size")
    position = attrs.get("position")
    parts = [p for p in (size, color if color != "unknown" else None) if p]
    text = " ".join(parts + [label]).replace("_", " ")
    if position:
        text += f" at the {str(position).replace('_', ' ')}"
    return text


def _scene_description(detections: Dict[str, Any]) -> str:
    return (detections.get("summary") or {}).get("scene_description") or ""


def _count_phrase(counts: Dict[str, int]) -> str:
    return ", ".join(f"{n} {_plural(label, n)}" for label, n in counts.items())


def _image_documents(result: Dict[str, Any], mid: str, base: Dict[str, Any]):
    detections = result.get("detections") or {}
    objects = detections.get("objects") or []
    docs: List[Document] = []
    for i, obj in enumerate(objects[:MAX_ITEM_DOCS]):
        label = obj.get("label") or obj.get("type") or "object"
        attrs = {k: obj.get(k) for k in ("color", "size", "position")}
        text = _describe(label, attrs)
        for rel in obj.get("key_relationships") or []:
            text += (
                f", {str(rel.get('relation', '')).replace('_', ' ')} {rel.get('to')}"
            )
        meta = dict(base, kind="object", label=label, color=attrs["color"])
        docs.append((f"{mid}:object:{i}", f"{text} in an image", _clean(meta)))
    counts = dict(Counter(o.get("label") or "object" for o in objects))
    return docs, counts


def _video_documents(result: Dict[str, Any], mid: str, base: Dict[str, Any]):
    detections = result.get("detections") or {}
    fps = float((detections.get("metadata") or {}).get("fps") or 0) or None
    summary = detections.get("summary") or {}
    characteristics = (summary.get("object_analysis") or {}).get(
        "object_characteristics"
    ) or {}

    # Collect attribute votes per track from the analysed keyframes.
    votes: Dict[Any, Dict[str, Counter]] = {}
    for dets in (detections.get("frame_detections") or {}).values():
        for det in dets:
            tid = det.get("track_id")
            if tid is None:
                continue
            bucket = votes.setdefault(tid, {})
            for key in ("color", "size", "position"):
                value = det.get(key) or (det.get("attributes") or {}).get(key)
                if value and value != "unknown":
                    bucket.setdefault(key, Counter())[value] += 1

    docs: List[Document] = []
    counts: Dict[str, int] = {}
    tracks = detections.get("tracks") or []
    for t in tracks[:MAX_ITEM_DOCS]:
        label = t.get("class_name") or t.get("label") or "object"
        counts[label] = counts.get(label, 0) + 1
        attrs = {
            key: counter.most_common(1)[0][0]
            for key, counter in votes.get(t.get("track_id"), {}).items()
        }
        start, end = t.get("first_seen"), t.get("last_seen")
        text = _describe(label, attrs)
        t0 = t1 = None
        if fps and start is not None and end is not None:
            t0, t1 = round(start / fps, 1), round(end / fps, 1)
            text += f" visible from {t0}s to {t1}s"
        behavior = (characteristics.get(label) or {}).get("movement_behavior")
        if behavior:
            text += f", {behavior.replace('_', ' ')}"
        meta = dict(
            base,
            kind="track",
            label=label,
            track_id=t.get("track_id"),
            color=attrs.get("color"),
            start_sec=t0,
            end_sec=t1,
        )
        tid = t.get("track_id", len(docs))
        docs.append((f"{mid}:track:{tid}", f"{text} in a video", _clean(meta)))
    return docs, counts


def _failed(result: Dict[str, Any]) -> bool:
    """True when processing failed; error text must never reach the index."""
    detections = result.get("detections") or {}
    explanation = str(result.get("explanation") or "")
    # Langvio reports LLM failures as "Error: ...", "Error analyzing the media: ..."
    # and "Error generating explanation: ..." instead of raising.
    return bool(detections.get("error")) or explanation.startswith("Error")


def build_documents(result: Dict[str, Any]) -> List[Document]:
    """
    Build every searchable document for one ``Pipeline.process()`` result.

    Returns an empty list for failed results (detector error or an
    ``Error:`` explanation), so failures are never indexed.
    """
    if _failed(result):
        return []
    media_path = result.get("media_path") or ""
    media_type = result.get("media_type") or "image"
    mid = media_id(media_path)
    base = {
        "media_id": mid,
        "media_path": os.path.abspath(media_path),
        "media_name": os.path.basename(media_path),
        "media_type": media_type,
    }

    if media_type == "video":
        item_docs, counts = _video_documents(result, mid, base)
    else:
        item_docs, counts = _image_documents(result, mid, base)

    detections = result.get("detections") or {}
    # Prefer the model's own count estimate for videos.
    estimated: Optional[Dict[str, int]] = (
        (detections.get("summary") or {}).get("counting_analysis") or {}
    ).get("estimated_objects")
    if estimated:
        counts = dict(estimated)

    query = result.get("query") or ""
    parts = [f"Query: {query}"] if query else []
    if result.get("explanation"):
        parts.append(str(result["explanation"]))
    scene = _scene_description(detections)
    if scene:
        parts.append(f"Scene: {scene}")
    if counts:
        parts.append(f"Contains {_count_phrase(counts)}.")

    qhash = hashlib.sha1(query.encode("utf-8")).hexdigest()[:8]
    summary_meta = _clean(
        dict(
            base,
            kind="summary",
            query=query,
            labels=",".join(sorted(counts)),
            n_objects=sum(counts.values()),
        )
    )
    docs: List[Document] = []
    if parts:
        docs.append((f"{mid}:summary:{qhash}", "\n".join(parts), summary_meta))
    docs.extend(item_docs)
    return docs
