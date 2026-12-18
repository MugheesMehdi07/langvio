# API reference

## Functions

### `langvio.create_pipeline(config_path=None, llm_name=None, vision_name=None, search=False, search_path=None)`

Create a configured pipeline.

| Parameter | Description |
| --- | --- |
| `config_path` | YAML configuration file, merged over the defaults |
| `llm_name` | Language processor: `qwen` (default), `qwen-3b`, `qwen-7b`, `qwen2-vl-7b` |
| `vision_name` | Vision processor: `qwen_vlm` (default), `qwen_vlm_3b`, `qwen_vlm_7b` |
| `search` | Index every processed result for vector search (needs `langvio[search]`) |
| `search_path` | Index folder (default `./.langvio_index`) |

Returns a `Pipeline`. If no Qwen processor can be set up, it prints an error and exits.

### `langvio.search_media(text, path=None, **kwargs)`

Search everything previously indexed. `kwargs` are `n_results`, `min_score`, `media_type`, `label`, `kind`, `media_path`. Returns a list of `SearchHit`, best first. See [Vector search](../guides/search.md).

## `Pipeline`

### `process(query, media_path) -> dict`

Analyze an image or video. Raises `FileNotFoundError` if the file is missing and `ValueError` if processors are not set. It accepts only these two arguments; change processors with the setters below.

Returns:

| Key | Contents |
| --- | --- |
| `query`, `media_path`, `media_type` | The request; `media_type` is `"image"` or `"video"` |
| `explanation` | Natural-language answer |
| `output_path` | Annotated image or video (default folder `./output`) |
| `detections` | Structured results, see below |
| `query_params` | Parsed targets, attributes and task |
| `highlighted_objects` | Objects that matched the query |

Detection logs are also written to `logs/detections_<media>_<timestamp>.json`.

### Other methods

| Method | Purpose |
| --- | --- |
| `set_llm_processor(name)` / `set_vision_processor(name)` | Change processors |
| `load_config(path)` | Load a YAML configuration |
| `enable_search(path=None, embedding_function=None)` | Start indexing results; returns the `SearchIndex` |
| `search(text, **kwargs)` | Search the pipeline's index |

## Detection results

**Images**: `detections` has `objects` and `summary`.

Each object has `id`, `label`, `type`, `confidence`, `bbox` (`[x1, y1, x2, y2]`), and when available `color`, `size`, `position`, and `key_relationships`. `summary` has `image_info`, `object_distribution` (by type, position, size, color), `notable_patterns`, `scene_description`, and `query_match` for attribute queries.

**Videos**: `detections` has:

| Key | Contents |
| --- | --- |
| `frame_detections` | Detections on analyzed keyframes, keyed by frame number |
| `render_detections` | Per-frame boxes used for drawing the annotated video |
| `tracks` | Tracks with `track_id`, `class_name`, `first_seen`, `last_seen`, `total_frames`, `bbox`, `history` |
| `summary` | `video_info`, `counting_analysis`, `temporal_relationships`, `object_analysis`, `primary_insights`, `scene_description` |
| `processing_info` | Frames analyzed and failed, model, processing seconds |
| `metadata` | `width`, `height`, `fps`, `total_frames` |

`summary.counting_analysis` includes `estimated_objects`, `max_simultaneous`, `unique_objects`, `confirmed_objects`, `total_crossings`, `objects_entered`, `objects_exited`, `net_flow`, `flow_direction` and `by_object_type`. See [Advanced features](../advanced/features.md) for how these are computed.

## `langvio.search`

### `SearchIndex(path=None, collection="langvio", embedding_function=None)`

Persistent ChromaDB index. Requires `langvio[search]`.

| Method | Purpose |
| --- | --- |
| `add_result(result)` | Index one `process()` result; returns documents written |
| `search(text, n_results=5, media_type=None, label=None, kind=None, media_path=None, min_score=None)` | Find matches; returns `list[SearchHit]` |
| `count()` | Documents stored |
| `delete_media(media_path)` | Remove one file's entries |
| `clear()` | Remove all entries |

### `SearchHit`

| Field | Meaning |
| --- | --- |
| `text` | The matched document text |
| `score` | Cosine similarity, higher is better |
| `kind` | `summary`, `object` or `track` |
| `media_path`, `media_type` | Source file and `image`/`video` |
| `metadata` | All stored metadata (label, color, track id, ...) |
| `start_sec`, `end_sec` | Time range for video tracks, otherwise `None` |

### `build_documents(result)`

Convert a `process()` result into `(id, text, metadata)` tuples. Returns an empty list for failed results.

## `langvio.registry`

`ModelRegistry` with `register_llm_processor(name, cls, **kwargs)`, `register_vision_processor(name, cls, **kwargs)`, `get_llm_processor(name)`, `get_vision_processor(name)`, `list_llm_processors()`, `list_vision_processors()` and `register_from_entrypoints()`.

## Base classes

- `langvio.vision.base.BaseVisionProcessor`: implement `process_image(image_path, query_params)` and `process_video(video_path, query_params, sample_rate)`.
- `langvio.llm.base.BaseLLMProcessor`: language processor with `parse_query(query)`, `generate_explanation(query, detections)` and `get_highlighted_objects()`.

## `Config`

`langvio.config.Config(config_path=None)` loads and merges YAML. Methods: `load_config`, `get_llm_config`, `get_vision_config`, `get_media_config`, `get_logging_config`, `save_config`.
