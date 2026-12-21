# Vector search

Index each analysis as it runs, then search across everything you've processed. Search runs locally and needs no extra API key. Install it with `pip install "langvio[search]"`.

## Index

```python
import langvio

pipeline = langvio.create_pipeline(search=True)       # index every result
pipeline.process("Track the elephants", "elephant.mp4")
pipeline.process("Find the people", "portrait.jpg")
```

```bash
langvio -q "Track the elephants" -m elephant.mp4 --index --index-dir ./my_index
```

You can also turn it on later with `pipeline.enable_search(path=None)`. Only runs made with search enabled are searchable, and failed runs are never indexed. Processing the same file again updates its entries instead of duplicating them.

## Search

```python
for hit in langvio.search_media("elephants drinking water", n_results=3, min_score=0.3):
    print(f"{hit.score:.2f}  {hit.media_path}  {hit.kind}  {hit.start_sec}-{hit.end_sec}s")
    print(hit.text)
```

```bash
langvio --search "elephants drinking water" --top-k 5 --index-dir ./my_index
```

`pipeline.search(text, **kwargs)` does the same against the pipeline's index.

| Option | Meaning |
| --- | --- |
| `n_results` | Maximum hits (default 5) |
| `min_score` | Drop weak matches. Scores around 0.5 and up are strong with the default embedder; 0.3 is a reasonable cut-off. |
| `media_type` | `"image"` or `"video"` |
| `label` | Only objects with this label, e.g. `"person"` |
| `kind` | `"summary"`, `"object"` or `"track"` |
| `media_path` | Only results from this file |

Search always returns the closest matches, even when nothing is relevant, so use `min_score` to cut noise.

## What a hit contains

`SearchHit` has `score` (cosine similarity, higher is better), `kind`, `media_path`, `media_type`, `text`, `metadata`, and for video tracks `start_sec` / `end_sec`.

| Kind | One per | Text contains |
| --- | --- | --- |
| `summary` | analysis | your query, the explanation, scene description, counts |
| `object` | object in an image | size, color, label, position, relationships |
| `track` | tracked object in a video | size, color, label, position, movement, time range |

## Storage and embeddings

- The index lives in `./.langvio_index` by default. Change it with `search_path=`, `path=`, `--index-dir` or the `LANGVIO_SEARCH_DIR` environment variable.
- It persists between sessions.
- Chroma's built-in embedding model (about 80 MB) downloads on first use.
- For a custom embedder, use `langvio.search.SearchIndex(path, embedding_function=...)`. An existing index keeps the embedder it was created with.
- Search is semantic over Qwen's text output, so it finds what the model reported, not things it never mentioned.

## Direct index access

```python
from langvio.search import SearchIndex

index = SearchIndex("./my_index")
index.count()                          # documents stored
index.delete_media("elephant.mp4")     # remove one file's entries
index.clear()                          # remove everything
```

## Frame vectors and asking questions

With search on, each video keyframe (and each image) is embedded with a local
CLIP model **while it is being read**, and stored in the `langvio_frames`
ChromaDB collection next to a JPEG copy. Qwen-VL then uses those vectors:

- During analysis, the frames closest to your query are the ones Qwen looks at
  to describe the scene (together with the first and last keyframe).
- Afterwards, `ask` retrieves matching frames and has Qwen check them, without
  re-analysing the video.

```python
pipeline = langvio.create_pipeline(search=True)
pipeline.process("Track the elephants", "elephant.mp4")

result = pipeline.ask("Is any elephant near water, and when?")
print(result["answer"])
for frame in result["frames"]:
    print(frame.media_path, frame.timestamp, frame.score)
```

```bash
langvio --ask "Is any elephant near water, and when?" --top-k 5
```

The CLIP models (about 600 MB) are downloaded once to `~/.cache/langvio/clip`;
set `FASTEMBED_CACHE_PATH` to put them elsewhere. Only the sampled keyframes are
indexed (about one per second, up to 24 per video), so very short events between
keyframes can be missed. `ask` sends the retrieved frames to your Qwen backend.

