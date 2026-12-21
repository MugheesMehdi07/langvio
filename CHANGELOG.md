# Changelog

## 0.0.19 - 2026-12-21

### Changed
- README shows a demo video in place of the GIF.

### Fixed
- A broken code fence in the README search section.

## 0.0.18 - 2026-12-21

### Added
- Frame vectors: with search enabled, keyframes and images are embedded with CLIP while they are read and stored in ChromaDB (`langvio_frames`).
- Qwen-VL describes video scenes from the frames retrieved for the query, plus the first and last keyframe.
- `Pipeline.ask()` and `langvio --ask` answer follow-up questions from retrieved frames without re-analyzing.
- `SearchIndex.search_frames()`.

### Changed
- The `search` extra now includes `fastembed`; the CLIP models (about 600 MB) download on first use.

## 0.0.17 - 2026-12-18

### Removed
- The legacy YOLO-World detectors and ByteTracker tracking (`yolo_world_v2_*`, `yolo*`, `yoloe*` vision processors, `langvio.vision.yolo_world`, `langvio.utils.tracking`) and the `ultralytics` dependency. Qwen-VL is the only vision backend.
- Unused detector-tuning settings from `default_config.yaml`.
- Dead module `langvio.vision.utils` (`TemporalObjectTracker`, `SpatialRelationshipAnalyzer`), which nothing imported.

### Changed
- Documentation rewritten for the current Qwen-VL and vector search implementation, with a new vector search guide.
- Explanation prompts no longer carry YOLO-specific labels.

## 0.0.16 - 2026-12-18

### Changed
- README rewritten around the current Qwen-VL + vector search implementation: removed legacy YOLO-World / ByteTracker material and old example outputs, refreshed install, CLI and Python commands, and expanded the architecture diagram.

## 0.0.15 - 2026-12-18

### Added
- README demo GIFs of vector search (`assets/langvio-search-demo.gif`) and a full analyze-then-search walkthrough (`assets/langvio-walkthrough.gif`).

### Changed
- Web app search results show the original file name instead of the internal upload name; footer year updated.

## 0.0.14 - 2026-12-18

### Fixed
- `langvio.search(...)` could only be called once: importing the `langvio.search` subpackage replaced the function with the module. The function is now `langvio.search_media(...)`.
- Search text no longer contains underscores from attribute names (`dark_gray` -> `dark gray`).

### Added
- `min_score` option on searches to drop weak matches.

## 0.0.13 - 2026-12-18

### Fixed
- Vector search no longer indexes LLM failure messages ("Error analyzing the media: ...", "Error generating explanation: ...") as content.

## 0.0.12 - 2026-12-18

### Added
- **Vector search** powered by ChromaDB (`pip install "langvio[search]"`).
  - `langvio.create_pipeline(search=True)` / `Pipeline.enable_search()` index every result.
  - `langvio.search_media(text, ...)` / `Pipeline.search(text, ...)` / `SearchIndex` query the index, with `media_type`, `label`, `kind` and `media_path` filters.
  - CLI: `--index`, `--index-dir`, `--search TEXT`, `--top-k`.
  - Web app: automatic indexing and a `/search` page.
- `LANGVIO_SEARCH_DIR` environment variable for the index location.

### Fixed
- CI installed a nonexistent `google` extra; it now installs `dev,search`.

## 0.0.11
- Qwen-VL (hosted API with local fallback) is the default backend; YOLO-World + ByteTracker kept as a legacy path.
