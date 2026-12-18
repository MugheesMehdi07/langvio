# Advanced features

## How an analysis runs

```mermaid
graph TD
    A[Query + image or video] --> B[Qwen-VL parses the query]
    B --> C{Media type}
    C -->|Image| D[Qwen-VL locates objects<br/>crop matching for attribute queries]
    C -->|Video| E[Sampled keyframes<br/>Qwen-VL locates objects]
    E --> F[Track across keyframes<br/>optical flow between them]
    F --> G[Match tracks to the query<br/>counts and movement summary]
    D --> H[Qwen-VL writes the explanation]
    G --> H
    H --> I[Annotated media + structured results]
    I --> J[(ChromaDB index)]
```

Query parsing, object location, attribute matching, scene description and the explanation are separate Qwen-VL calls. Language and vision processors resolve their backend independently; processors that use the same local model share its weights.

## Video analysis

Locating objects costs seconds per frame, so videos are analyzed on **sampled keyframes**: about one per second, capped by `max_video_frames`.

- **Tracking**: keyframe detections are linked into tracks using labels, box overlap and a constant-velocity prediction with a size-normalized distance gate. Plain frame-to-frame matching breaks down at one-second spacing.
- **Propagation**: boxes between keyframes are followed with CPU optical flow, with linear interpolation as the fallback, so the rendered video is smooth.
- **Attribute matching**: for queries like "the person wearing glasses", clear crops of each candidate track from several moments are checked, which helps keep the selected identity consistent.
- **Summaries**: counts, peak simultaneous objects, movement behavior (stationary, moving, fast), dominant directions and midline crossings.

### Reading the counts

`counting_analysis.estimated_objects` is the larger of the confirmed-track count and the peak simultaneous count for each label. `unique_objects` also includes tracks seen only once, so it can overcount re-detections. Crossing statistics use the vertical midline with a dead zone, and entry/exit figures are inferred from each track's first and last observations. Movement labels use image-relative displacement, not calibrated speed.

### Limits

Fast motion, occlusion, crowded scenes and very brief appearances can fragment tracks or miss objects. The `confidence` value on boxes (default 0.9) is assigned, not a calibrated probability. Movement and activity labels are summary heuristics, not an action-recognition model. Failed keyframes are reported in `processing_info`; if every keyframe fails, processing raises an error.

## Extending Langvio

Processors are registered by name in a registry. A vision processor implements `process_image` and `process_video`; an LLM processor implements the query-parsing and explanation steps (`BaseLLMProcessor`).

```python
import langvio
from langvio.vision.base import BaseVisionProcessor

class MyVisionProcessor(BaseVisionProcessor):
    def process_image(self, image_path, query_params):
        return {"objects": [...], "summary": {...}}

    def process_video(self, video_path, query_params, sample_rate=2):
        return {"frame_detections": {...}, "tracks": [...], "summary": {...}}

langvio.registry.register_vision_processor("my_vision", MyVisionProcessor)
pipeline = langvio.create_pipeline(vision_name="my_vision")
```

Match the result shapes in the [API reference](../reference/api.md) so explanations, visualization and search keep working. A package can also publish processors under the entry-point groups `langvio.llm_processors` and `langvio.vision_processors`; call `langvio.registry.register_from_entrypoints()` to load them.

## Search internals

Each result becomes `summary`, `object` or `track` documents stored in a persistent ChromaDB collection using cosine similarity. See [Vector search](../guides/search.md).
