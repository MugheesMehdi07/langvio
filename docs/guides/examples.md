# Examples

Runnable scripts live in [`examples/`](https://github.com/MugheesMehdi07/langvio/tree/master/examples). Set `OPENROUTER_API_KEY` first (see [Getting started](../getting-started/getting_started.md)).

## Identify and describe

```python
import langvio

pipeline = langvio.create_pipeline()

pipeline.process("What objects are in this image?", "scene.jpg")
pipeline.process("Describe what is happening", "scene.jpg")
pipeline.process("Is there a dog in this image?", "park.jpg")        # verification
```

## Count

```python
result = pipeline.process("How many cars are in this parking lot?", "parking.jpg")
print(result["explanation"])

result = pipeline.process("Count the people", "crowd.mp4")
counts = result["detections"]["summary"]["counting_analysis"]
print(counts["estimated_objects"])      # distinct objects per label
print(counts["max_simultaneous"])       # peak number visible at once
```

For videos, use `counting_analysis` rather than the raw detection total: the CLI's printed totals count observations across keyframes, not distinct objects.

## Attributes

```python
pipeline.process("Find all red objects", "scene.jpg")
pipeline.process("Find the person wearing glasses", "crowd.jpg")
pipeline.process("Track the person in the yellow jacket", "street.mp4")
```

Descriptive queries are checked against crops of each candidate, and for video against several views of each track.

## Spatial relationships

```python
pipeline.process("What objects are on the table?", "kitchen.jpg")
pipeline.process("Which people are standing next to a bus?", "bus_stop.jpg")
```

## Video

```python
result = pipeline.process("Track the elephants and describe their movement", "elephant.mp4")

summary = result["detections"]["summary"]
print(summary["video_info"]["duration_seconds"], summary["video_info"]["activity_level"])
print(summary["counting_analysis"]["estimated_objects"])
print(summary["temporal_relationships"]["movement_patterns"])
print(result["detections"]["processing_info"])      # frames analyzed / failed, model, timing
```

## Index and search

```python
pipeline = langvio.create_pipeline(search=True)
pipeline.process("Track the elephants", "elephant.mp4")
pipeline.process("Find the people", "portrait.jpg")

for hit in langvio.search_media("elephants drinking water", n_results=3, min_score=0.3):
    print(hit.score, hit.media_path, hit.kind, hit.start_sec, hit.end_sec)
```

See [Vector search](search.md) for filters and options.

## Several files

```python
import glob

pipeline = langvio.create_pipeline(search=True)
for path in glob.glob("videos/*.mp4"):
    pipeline.process("Describe what is happening", path)

langvio.search_media("a person running", media_type="video", kind="track")
```

## Custom configuration

```python
pipeline = langvio.create_pipeline(config_path="examples/config_examples/custom_model_config.yaml")
```
