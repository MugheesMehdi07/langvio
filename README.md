# Langvio

**Ask questions about images and videos in plain English. Search everything you've analyzed.**

[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%20to%203.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PyPI version](https://badge.fury.io/py/langvio.svg)](https://pypi.org/project/langvio/)
[![Documentation](https://img.shields.io/badge/docs-latest-brightgreen.svg)](https://langvio.readthedocs.io/)

![Searching analyzed media in plain English](https://raw.githubusercontent.com/MugheesMehdi07/langvio/master/assets/langvio-search-demo.gif)

Langvio uses [Qwen-VL](https://github.com/QwenLM/Qwen2.5-VL) to understand images and videos. You ask a question, and it returns an explanation, structured detections, and an annotated image or video. Every result can be indexed into a local [ChromaDB](https://www.trychroma.com/) store, so you can later find it by describing what you're looking for.

- **Ask in plain English**: "Count the people", "Track the person wearing glasses", "What is happening here?"
- **Images and videos**: objects are located and tracked across video keyframes, with counts and movement summaries.
- **Annotated output**: bounding boxes, labels and tracking overlays.
- **Vector search**: find analyzed media by description, with the time range where objects appear.
- **CLI, Python API and web app.**

## Installation

```bash
pip install langvio                 # core
pip install "langvio[search]"       # + vector search (ChromaDB)
pip install "langvio[webapp]"       # + Flask web app
pip install "langvio[vlm]"          # + run Qwen-VL locally instead of via API
```

Requires Python 3.10–3.12.

## Setup

Langvio calls Qwen-VL through an OpenAI-compatible API ([OpenRouter](https://openrouter.ai/keys) by default). Create a key, then put it in a `.env` file in your working directory (or export it):

```env
OPENROUTER_API_KEY=sk-or-...
```

Without a key, Langvio runs Qwen2.5-VL locally. This needs `langvio[vlm]`, downloads several GB of weights on first use, and a GPU is strongly recommended.

## Quick start

```python
import langvio

pipeline = langvio.create_pipeline()

result = pipeline.process("What objects are in this image?", "photo.jpg")
print(result["explanation"])
print(result["output_path"])        # annotated image

result = pipeline.process("Track the people and count them", "crowd.mp4")
print(result["explanation"])
print(result["detections"]["summary"]["counting_analysis"]["estimated_objects"])
```

Command line:

```bash
langvio --query "Count the cars" --media street.jpg
langvio --query "Track the person wearing glasses" --media crowd.mp4 --output ./results
```

## Vector search

Index each analysis as it runs, then search across everything you've processed. Search runs locally and needs no extra API key.

```python
import langvio

pipeline = langvio.create_pipeline(search=True)       # index every result
pipeline.process("Track the elephants", "elephant.mp4")
pipeline.process("Find the people", "portrait.jpg")

for hit in langvio.search_media("elephants drinking water", n_results=3):
    print(f"{hit.score:.2f}  {hit.media_path}  {hit.kind}  {hit.start_sec}-{hit.end_sec}s")
    print(hit.text)
```

```bash
langvio -q "Track the elephants" -m elephant.mp4 --index       # analyze and index
langvio --search "elephants drinking water" --top-k 5          # search later
```

Narrow results with `media_type="video"`, `label="person"`, `kind="track"`, `media_path=...`, or drop weak matches with `min_score=0.3`. Hits have a `score` (cosine similarity, higher is better), `kind` (`summary`, `object` or `track`), `media_path`, `media_type`, `text`, and for video tracks `start_sec` / `end_sec`.

What is indexed per analysis:

| Kind | One per | Text contains |
| --- | --- | --- |
| `summary` | analysis | your query, the explanation, scene description, counts |
| `object` | object in an image | size, color, label, position, relationships |
| `track` | tracked object in a video | size, color, label, position, movement, time range |

The index lives in `./.langvio_index` (override with `search_path=` or `LANGVIO_SEARCH_DIR`) and persists between sessions. Only runs made with search enabled are searchable, and failed runs are never indexed. Chroma's built-in embedding model (about 80 MB) downloads on first use.

Keyframes are also embedded with CLIP while the video is read and stored in ChromaDB (about 600 MB of models, downloaded once). Qwen-VL uses them to pick the frames it describes, and to answer follow-up questions without re-analyzing:

```bash
langvio --ask "Is any elephant near water, and when?"
``` For a custom embedder, use `langvio.search.SearchIndex(embedding_function=...)`.

## Web app

```bash
git clone https://github.com/MugheesMehdi07/langvio.git
cd langvio
pip install -e ".[webapp,search]"
cp .env.template .env        # then set OPENROUTER_API_KEY
cd webapp
python run_server.py
```

Open http://localhost:5001. Upload an image or video (PNG, JPG, MP4, MOV, AVI, WebM; up to 100 MB), ask a question, and view the annotated result. The **Search** page finds anything you've analyzed.

## Results

`pipeline.process(query, media_path)` returns a dict:

| Field | Contents |
| --- | --- |
| `explanation` | Natural-language answer |
| `output_path` | Annotated image or video (default folder `./output`) |
| `detections` | Images: `objects`, `summary`. Videos: `frame_detections`, `tracks`, `summary`, `processing_info`, `metadata` |
| `query_params` | Parsed targets, attributes and task |
| `highlighted_objects` | Objects that matched your query |
| `query`, `media_path`, `media_type` | The request |

For videos, use `detections["summary"]["counting_analysis"]` for counts. `estimated_objects` is the distinct-object estimate and `max_simultaneous` is the peak number visible at once. Counts, movement labels and confidence values come from sampled keyframes and model output, not calibrated measurements.

## Configuration

**Command-line options**

| Option | Purpose |
| --- | --- |
| `-q`, `--query` / `-m`, `--media` | What to ask, and about which file |
| `-o`, `--output` | Output folder |
| `--index`, `--index-dir` | Add the result to the search index; index folder |
| `--search TEXT`, `--top-k N` | Search the index instead of analyzing |
| `--backend auto\|api\|local` | Hosted API (default when a key is set) or local weights |
| `--api-key`, `--api-model`, `--api-base-url` | Use another key, model or OpenAI-compatible endpoint |
| `-c`, `--config FILE` | Custom YAML configuration |
| `--list-models` | Show available models |

**Environment variables**: `OPENROUTER_API_KEY` (or `QWEN_API_KEY`), `QWEN_API_MODEL`, `QWEN_API_BASE_URL`, `LANGVIO_BACKEND`, `LANGVIO_SEARCH_DIR`.

**Models**: the default hosted model is `qwen/qwen3-vl-30b-a3b-instruct`. Any OpenAI-compatible endpoint with image input works (OpenRouter, Alibaba Model Studio, vLLM). Locally it loads `Qwen/Qwen2.5-VL-3B-Instruct`, or the 7B model with `create_pipeline(llm_name="qwen-7b", vision_name="qwen_vlm_7b")`.

**Video tuning**: pass a YAML file with `config_path=` / `--config`; it merges over the [defaults](langvio/default_config.yaml).

```yaml
vision:
  models:
    qwen_vlm:
      max_video_frames: 24        # keyframes analyzed per video
      keyframes_per_second: 1.0   # sampling density
      max_image_size: 1024        # longest image side sent to the model
      api_concurrency: 4          # parallel API requests
```

More keyframes and larger images give more detail at the cost of latency and API calls.

## How it works

```mermaid
graph TD
    A[Query + image or video] --> B[Qwen-VL parses the query<br/>targets, attributes, task]
    B --> C{Media type}
    C -->|Image| D[Qwen-VL locates objects<br/>crop matching for attribute queries]
    C -->|Video| E[Sampled keyframes<br/>Qwen-VL locates objects]
    E --> F[Track objects across keyframes<br/>optical flow between them]
    F --> G[Match tracks to the query<br/>counts and movement summary]
    D --> H[Qwen-VL writes the explanation]
    G --> H
    H --> I[Annotated image or video<br/>+ structured results]
    I --> J[(ChromaDB index)]
    J --> K[Search by description<br/>CLI, Python or web app]
```

Query parsing, object location, attribute matching and the explanation are separate Qwen-VL calls. Videos are analyzed on sampled keyframes; boxes between keyframes are followed with optical flow (interpolated as a fallback).

## Development

```bash
git clone https://github.com/MugheesMehdi07/langvio.git
cd langvio
pip install -e ".[dev,search]"
pytest
black langvio
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [changelog](CHANGELOG.md).

## Links

[GitHub](https://github.com/MugheesMehdi07/langvio) · [PyPI](https://pypi.org/project/langvio/) · [Documentation](https://langvio.readthedocs.io/) · [Issues](https://github.com/MugheesMehdi07/langvio/issues)

## License

MIT. See [LICENSE](LICENSE).

Langvio uses third-party models and libraries that have their own terms: the [Qwen-VL license](https://github.com/QwenLM/Qwen2.5-VL/blob/main/LICENSE) for the models, your API provider's terms (OpenRouter, etc.) when using the hosted backend.

Built with Qwen-VL, ChromaDB, OpenRouter, Hugging Face Transformers, LangChain and OpenCV.
