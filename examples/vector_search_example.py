"""
Vector search example: analyze media once, then find it later in plain English.

Requires: pip install "langvio[search]"
"""

import langvio

# search=True indexes every result into ./.langvio_index (ChromaDB)
pipeline = langvio.create_pipeline(search=True)

for query, media in [
    ("Describe the animals", "videos/elephant.mp4"),
    ("Find the people", "videos/eren.jpg"),
]:
    pipeline.process(query, media)

# Search across everything indexed - this also works in a later session
for hit in langvio.search_media("an elephant walking", n_results=3):
    when = f" ({hit.start_sec}s-{hit.end_sec}s)" if hit.start_sec is not None else ""
    print(f"{hit.score:.2f}  {hit.media_path}{when}  [{hit.kind}]")
    print(f"      {hit.text}")

# Narrow the search
videos_only = langvio.search_media("elephant", media_type="video", kind="track")
