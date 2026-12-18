# Configuration

Langvio works with no configuration beyond an API key. This page covers what you can change.

## Backends

| Backend | When | Needs |
| --- | --- | --- |
| `api` | Qwen-VL over an OpenAI-compatible API | an API key |
| `local` | Qwen2.5-VL weights run in-process | `pip install "langvio[vlm]"`, several GB of weights, a GPU is strongly recommended |
| `auto` (default) | `api` if a key is set, otherwise `local` | |

Choose with `--backend`, `LANGVIO_BACKEND`, or the `backend` setting of a processor. `LANGVIO_BACKEND` wins over the YAML setting. An API failure does not switch to local inference automatically.

## Environment variables

| Variable | Purpose |
| --- | --- |
| `OPENROUTER_API_KEY` (or `QWEN_API_KEY`) | API key for the hosted backend |
| `QWEN_API_BASE_URL` | Any OpenAI-compatible endpoint with image input (OpenRouter, Alibaba Model Studio, vLLM). Default `https://openrouter.ai/api/v1` |
| `QWEN_API_MODEL` | Hosted model id. Default `qwen/qwen3-vl-30b-a3b-instruct` |
| `LANGVIO_BACKEND` | `auto`, `api` or `local` |
| `LANGVIO_SEARCH_DIR` | Vector search index folder (default `./.langvio_index`) |
| `LANGVIO_DEFAULT_LLM`, `LANGVIO_DEFAULT_VISION` | Default processor names |
| `HF_HOME`, `HF_TOKEN` | Hugging Face cache and token (local backend) |

Langvio loads a `.env` file from the working directory when it is imported.

## Models

| Name | Local model | Default hosted model |
| --- | --- | --- |
| `qwen` | `Qwen/Qwen2.5-VL-3B-Instruct` | `qwen/qwen3-vl-30b-a3b-instruct` |
| `qwen-3b` | `Qwen/Qwen2.5-VL-3B-Instruct` | `qwen/qwen3-vl-8b-instruct` |
| `qwen-7b` | `Qwen/Qwen2.5-VL-7B-Instruct` | `qwen/qwen3-vl-30b-a3b-instruct` |
| `qwen2-vl-7b` | `Qwen/Qwen2-VL-7B-Instruct` | `qwen/qwen2.5-vl-72b-instruct` |

Vision aliases are `qwen_vlm`, `qwen_vlm_3b` and `qwen_vlm_7b`. The language and vision processors are chosen separately, so change both:

```python
pipeline = langvio.create_pipeline(llm_name="qwen-7b", vision_name="qwen_vlm_7b")
```

Run `langvio --list-models` to see what is registered.

## YAML configuration

Pass a file with `create_pipeline(config_path="config.yaml")` or `--config config.yaml`. It is merged over the [defaults](https://github.com/MugheesMehdi07/langvio/blob/master/langvio/default_config.yaml), so list only what you change. See `examples/config_examples/custom_model_config.yaml`.

```yaml
llm:
  default: "qwen"
  models:
    qwen:
      model_name: "Qwen/Qwen2.5-VL-3B-Instruct"     # local backend
      api_model: "qwen/qwen3-vl-30b-a3b-instruct"   # hosted backend
      model_kwargs:
        temperature: 0.2
        max_new_tokens: 1024

vision:
  default: "qwen_vlm"
  models:
    qwen_vlm:
      max_video_frames: 24
      keyframes_per_second: 1.0
      max_image_size: 1024
      api_concurrency: 4

media:
  output_dir: "./output"
  visualization:
    box_color: [0, 255, 0]
    line_thickness: 2

logging:
  level: "INFO"
  file: "langvio.log"
```

Processor-level `api_model` and `api_base_url` take precedence over `QWEN_API_MODEL` and `QWEN_API_BASE_URL`, and the shipped entries already set `api_model`. To change the hosted model reliably, set it in YAML. The same API options (`api_model`, `api_base_url`, `api_key_env`, `api_extra_body`, `api_timeout`, `api_max_retries`) exist on both the language and vision entries, so set them on both.

## Video settings

| Setting (`vision.models.qwen_vlm`) | Default | Purpose |
| --- | --- | --- |
| `max_video_frames` | 24 | Keyframe budget per video |
| `keyframes_per_second` | 1.0 | Sampling density, reduced for long clips to fit the budget |
| `max_image_size` | 1024 | Longest image side sent to the model |
| `api_concurrency` | 4 | Parallel API requests |
| `optical_flow`, `flow_size` | `true`, 640 | Follow boxes between keyframes on the CPU |
| `auto_vocabulary` | `true` | Suggest consistent labels when the query names no objects |
| `repetition_min_run` | 5 | Filter runs of repetitive boxes (0 disables) |
| `match_views`, `match_batch_size` | 2, 12 | Crops per track and tracks per call for attribute queries |
| `scene_description`, `scene_frames` | `true`, 4 | Scene context for explanations |

More keyframes and larger images give more detail at the cost of latency and API calls. Attribute matching and label discovery add calls.

## Command-line options

| Option | Purpose |
| --- | --- |
| `-q`, `--query` / `-m`, `--media` | What to ask, and about which file |
| `-o`, `--output` | Output folder |
| `-c`, `--config` | YAML configuration |
| `-l`, `--llm` / `-v`, `--vision` | Processor names |
| `--backend auto\|api\|local` | Backend |
| `--api-key`, `--api-model`, `--api-base-url` | API settings |
| `--index`, `--index-dir` | Index the result; index folder |
| `--search TEXT`, `--top-k N` | Search the index instead of analyzing |
| `--log-level`, `--log-file` | Logging |
| `--list-models` | List registered processors |
