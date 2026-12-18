# Getting started

## Install

```bash
pip install langvio                 # core
pip install "langvio[search]"       # + vector search (ChromaDB)
pip install "langvio[webapp]"       # + Flask web app
pip install "langvio[vlm]"          # + run Qwen-VL locally instead of via API
```

Requires Python 3.10–3.12.

## Set up a key

Langvio calls Qwen-VL through an OpenAI-compatible API ([OpenRouter](https://openrouter.ai/keys) by default). Put your key in a `.env` file in your working directory, or export it:

```env
OPENROUTER_API_KEY=sk-or-...
```

Without a key, Langvio runs Qwen2.5-VL locally. That needs `langvio[vlm]`, downloads several GB of weights on first use, and a GPU is strongly recommended. When you run the CLI interactively without a key, it offers to save one to `.env` for you.

## Analyze an image or video

```python
import langvio

pipeline = langvio.create_pipeline()

result = pipeline.process("What objects are in this image?", "photo.jpg")
print(result["explanation"])
print(result["output_path"])        # annotated image

result = pipeline.process("Track the people and count them", "crowd.mp4")
counts = result["detections"]["summary"]["counting_analysis"]
print(counts["estimated_objects"])
```

From the command line:

```bash
langvio --query "Count the cars" --media street.jpg
langvio --query "Track the person wearing glasses" --media crowd.mp4 --output ./results
```

Annotated media is written to `./output` by default, and detection logs to `./logs`.

## Search what you've analyzed

```bash
pip install "langvio[search]"
langvio -q "Track the elephants" -m elephant.mp4 --index
langvio --search "elephants drinking water"
```

See [Vector search](../guides/search.md).

## Run the web app

```bash
git clone https://github.com/MugheesMehdi07/langvio.git
cd langvio
pip install -e ".[webapp,search]"
cp .env.template .env        # then set OPENROUTER_API_KEY
cd webapp
python run_server.py
```

Open <http://localhost:5001>. Upload an image or video (PNG, JPG, MP4, MOV, AVI, WebM; up to 100 MB), ask a question, and view the annotated result. The **Search** page finds anything you've analyzed.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `HTTP 402: Insufficient credits` | Add credits to your OpenRouter account, or use `--backend local`. |
| Model downloads on every run | Set `HF_HOME` to a persistent folder (local backend). |
| `Vector search needs ChromaDB` | `pip install "langvio[search]"` |
| Slow on long videos | Lower `max_video_frames` (see [Configuration](../guides/configuration.md)). |
