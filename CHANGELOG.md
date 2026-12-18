# Changelog

## 0.0.13 - 2026-12-18

### Fixed
- Vector search no longer indexes LLM failure messages ("Error analyzing the media: ...", "Error generating explanation: ...") as content.

## 0.0.12 - 2026-12-18

### Added
- **Vector search** powered by ChromaDB (`pip install "langvio[search]"`).
  - `langvio.create_pipeline(search=True)` / `Pipeline.enable_search()` index every result.
  - `langvio.search(text, ...)` / `Pipeline.search(text, ...)` / `SearchIndex` query the index, with `media_type`, `label`, `kind` and `media_path` filters.
  - CLI: `--index`, `--index-dir`, `--search TEXT`, `--top-k`.
  - Web app: automatic indexing and a `/search` page.
- `LANGVIO_SEARCH_DIR` environment variable for the index location.

### Fixed
- CI installed a nonexistent `google` extra; it now installs `dev,search`.

## 0.0.11
- Qwen-VL (hosted API with local fallback) is the default backend; YOLO-World + ByteTracker kept as a legacy path.
