# Langvio

Ask questions about images and videos in plain English, and search everything you've analyzed.

Langvio uses [Qwen-VL](https://github.com/QwenLM/Qwen2.5-VL) to understand visual media. You ask a question; it returns an explanation, structured detections and an annotated image or video. Results can be indexed into a local [ChromaDB](https://www.trychroma.com/) store so you can find them later by describing what you're looking for.

![Searching analyzed media](https://raw.githubusercontent.com/MugheesMehdi07/langvio/master/assets/langvio-search-demo.gif)

## Features

- **Natural-language queries**: "Count the people", "Track the person wearing glasses", "What is happening here?"
- **Images and videos**: objects are located and tracked across video keyframes, with counts and movement summaries.
- **Annotated output**: bounding boxes, labels and tracking overlays.
- **Vector search**: find analyzed media by description, with the time range where objects appear.
- **Hosted or local**: Qwen-VL through an OpenAI-compatible API (OpenRouter by default), or local weights.
- **CLI, Python API and web app.**

## Quick example

```python
import langvio

pipeline = langvio.create_pipeline(search=True)       # search=True indexes each result

result = pipeline.process("Track the elephants and describe their movement", "elephant.mp4")
print(result["explanation"])

for hit in langvio.search_media("elephants drinking water"):
    print(hit.score, hit.media_path, hit.kind, hit.start_sec, hit.end_sec)
```

## Where to go next

| | |
| --- | --- |
| [Getting started](getting-started/getting_started.md) | Install, set up an API key, run your first query |
| [Configuration](guides/configuration.md) | Backends, models, video settings, environment variables |
| [Vector search](guides/search.md) | Index and search your results |
| [Examples](guides/examples.md) | Common queries and workflows |
| [Advanced features](advanced/features.md) | How video analysis works, extending Langvio |
| [API reference](reference/api.md) | Functions, classes and result formats |

Langvio is MIT licensed. Source: [GitHub](https://github.com/MugheesMehdi07/langvio) · Package: [PyPI](https://pypi.org/project/langvio/).
