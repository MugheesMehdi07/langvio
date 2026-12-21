"""
Command-line interface for langvio
"""

import argparse
import logging
import os
import sys

from langvio import create_pipeline
from langvio.llm.qwen_api import DEFAULT_API_KEY_ENV
from langvio.utils.file_utils import is_image_file, is_video_file
from langvio.utils.logging import setup_logging


def _prompt_for_api_key_if_missing() -> None:
    """Interactively ask for an OpenRouter key when none is configured.

    Skipped when a key is already set, when the user forced ``--backend local``,
    or when stdin isn't a TTY (so scripts/CI don't block). Pressing Enter at the
    prompt leaves the environment untouched, which lets the backend fall back to
    local weights.
    """
    if os.environ.get(DEFAULT_API_KEY_ENV) or os.environ.get("QWEN_API_KEY"):
        return
    if os.environ.get("LANGVIO_BACKEND", "").lower() == "local":
        return
    if not sys.stdin.isatty():
        return

    print(
        "No OpenRouter API key found. Enter one to use the hosted Qwen-VL API\n"
        "(get a key at https://openrouter.ai/keys), or press Enter to run the\n"
        "model locally (requires `pip install langvio[vlm]`)."
    )
    try:
        key = input("OPENROUTER_API_KEY: ").strip()
    except EOFError:
        return
    if not key:
        return

    os.environ[DEFAULT_API_KEY_ENV] = key
    _persist_key_to_dotenv(key)


def _persist_key_to_dotenv(key: str) -> None:
    """Save the API key to ./.env so the user isn't prompted again."""
    env_path = os.path.join(os.getcwd(), ".env")
    line = f"{DEFAULT_API_KEY_ENV}={key}\n"
    try:
        if os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            replaced = False
            for i, existing in enumerate(lines):
                if existing.lstrip().startswith(f"{DEFAULT_API_KEY_ENV}="):
                    lines[i] = line
                    replaced = True
                    break
            if not replaced:
                if lines and not lines[-1].endswith("\n"):
                    lines[-1] += "\n"
                lines.append(line)
            with open(env_path, "w", encoding="utf-8") as f:
                f.writelines(lines)
        else:
            with open(env_path, "w", encoding="utf-8") as f:
                f.write(line)
        print(f"Saved {DEFAULT_API_KEY_ENV} to {env_path}")
    except OSError as exc:
        print(
            f"Warning: could not write {env_path} ({exc}); using the key for "
            "this run only.",
            file=sys.stderr,
        )


def main():
    """Main entry point for the langvio CLI"""
    # Parse arguments
    parser = argparse.ArgumentParser(
        description="langvio: natural language analysis of images and videos "
        "with Qwen-VL"
    )

    # Required unless --list-models is given
    parser.add_argument("--query", "-q", help="Natural language query")
    parser.add_argument("--media", "-m", help="Path to image or video file")

    # Optional arguments
    parser.add_argument("--config", "-c", help="Path to configuration file")
    parser.add_argument("--llm", "-l", help="Qwen LLM processor to use (default: qwen)")
    parser.add_argument(
        "--vision", "-v", help="Vision processor to use (default: qwen_vlm)"
    )
    parser.add_argument("--output", "-o", help="Output directory for processed media")
    parser.add_argument(
        "--api-key",
        help="Qwen API key (defaults to OPENROUTER_API_KEY / QWEN_API_KEY)",
    )
    parser.add_argument(
        "--api-model",
        help="Hosted Qwen-VL model id, e.g. qwen/qwen3-vl-8b-instruct",
    )
    parser.add_argument(
        "--api-base-url",
        help="OpenAI-compatible endpoint (defaults to OpenRouter)",
    )
    parser.add_argument(
        "--backend",
        choices=["api", "local", "auto"],
        help="Run Qwen-VL over the API or with local weights "
        "(default: auto - API if a key is set, else local)",
    )
    parser.add_argument(
        "--search",
        metavar="TEXT",
        help="Search previously indexed results instead of processing media "
        '(needs pip install "langvio[search]")',
    )
    parser.add_argument(
        "--index",
        action="store_true",
        help="Add this run's results to the vector search index",
    )
    parser.add_argument(
        "--index-dir", help="Search index directory (default: ./.langvio_index)"
    )
    parser.add_argument(
        "--top-k", type=int, default=5, help="Number of search results (default: 5)"
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level",
    )
    parser.add_argument("--log-file", help="Path to log file")
    parser.add_argument(
        "--list-models", action="store_true", help="List available models and exit"
    )

    parser.add_argument(
        "--ask",
        metavar="QUESTION",
        help="Answer a question from indexed frames (narrow with --media)",
    )

    args = parser.parse_args()
    if args.search:
        return run_search(args)
    if not (args.list_models or args.ask) and not (args.query and args.media):
        parser.error("the following arguments are required: --query/-q, --media/-m")

    # Set up logging
    setup_logging({"level": args.log_level, "file": args.log_file})

    logger = logging.getLogger(__name__)

    # CLI flags map onto the env vars the Qwen backend already reads, so they
    # take precedence over .env (which was loaded when langvio was imported).
    for value, env_var in (
        (args.api_key, DEFAULT_API_KEY_ENV),
        (args.api_key, "QWEN_API_KEY"),
        (args.api_model, "QWEN_API_MODEL"),
        (args.api_base_url, "QWEN_API_BASE_URL"),
        (args.backend, "LANGVIO_BACKEND"),
    ):
        if value:
            os.environ[env_var] = value

    _prompt_for_api_key_if_missing()

    # List models if requested
    if args.list_models:
        list_available_models()
        return 0

    if args.ask:
        return run_ask(args)

    # Check if media file exists
    if not os.path.exists(args.media):
        logger.error("Media file not found: %s", args.media)
        return 1

    # Check if media file is supported
    if not is_image_file(args.media) and not is_video_file(args.media):
        logger.error("Unsupported media file format: %s", args.media)
        return 1

    try:
        # Create pipeline
        pipeline = create_pipeline(
            config_path=args.config,
            llm_name=args.llm,
            vision_name=args.vision,
            search=args.index,
            search_path=args.index_dir,
        )

        # Update output directory if specified
        if args.output:
            pipeline.config.config["media"]["output_dir"] = args.output
            os.makedirs(args.output, exist_ok=True)

        # Process query
        result = pipeline.process(args.query, args.media)

        # Print results
        print("\n===== langvio Results =====")
        print("Query: {}".format(result["query"]))
        print("Media: {} ({})".format(result["media_path"], result["media_type"]))
        print("Output: {}".format(result["output_path"]))
        print("\nExplanation: {}".format(result["explanation"]))
        print("\nDetection summary:")

        # Count detections by label. The detections payload can take a few
        # shapes (per-frame mapping, or a single {"objects": [...], "summary":
        # {...}} dict), so walk it defensively and count anything with a label.
        counts = {}

        def _iter_objects(container):
            if isinstance(container, dict):
                if isinstance(container.get("objects"), list):
                    yield from container["objects"]
                else:
                    for value in container.values():
                        yield from _iter_objects(value)
            elif isinstance(container, list):
                for item in container:
                    if isinstance(item, dict) and "label" in item:
                        yield item
                    else:
                        yield from _iter_objects(item)

        for det in _iter_objects(result.get("detections", {})):
            label = det.get("label")
            if label is not None:
                counts[label] = counts.get(label, 0) + 1

        for label, count in counts.items():
            print("- {}: {}".format(label, count))

        print("\nProcessing complete!")
        return 0

    except Exception as e:
        logger.error("Error processing query: %s", e, exc_info=True)
        return 1


def run_ask(args) -> int:
    """Handle ``langvio --ask QUESTION``."""
    try:
        pipeline = create_pipeline(
            config_path=args.config,
            llm_name=args.llm,
            vision_name=args.vision,
            search=True,
            search_path=args.index_dir,
        )
        result = pipeline.ask(args.ask, media_path=args.media, n_frames=args.top_k)
    except Exception as e:
        print("Error: {}".format(e), file=sys.stderr)
        return 1
    print(result["answer"])
    if result["frames"]:
        print("\nFrames retrieved from ChromaDB:")
        for hit in result["frames"]:
            when = "" if hit.timestamp is None else " at {}s".format(hit.timestamp)
            name = os.path.basename(hit.media_path)
            print("- {}{} (similarity {:.2f})".format(name, when, hit.score))
    return 0


def run_search(args) -> int:
    """Handle ``langvio --search TEXT``."""
    from langvio.search import SearchIndex

    try:
        hits = SearchIndex(args.index_dir).search(args.search, n_results=args.top_k)
    except ImportError as exc:
        print(exc, file=sys.stderr)
        return 1
    if not hits:
        print("No results. Index media first with: langvio -q ... -m ... --index")
        return 0
    for i, hit in enumerate(hits, 1):
        when = ""
        if hit.start_sec is not None:
            when = " [{}s-{}s]".format(hit.start_sec, hit.end_sec)
        print(
            "{}. ({:.2f}) {} - {}{}".format(
                i,
                hit.score,
                hit.metadata.get("media_name", hit.media_path),
                hit.kind,
                when,
            )
        )
        print("   " + hit.text.replace("\n", "\n   "))
    return 0


def list_available_models():
    """List all available models in the registry"""
    from langvio import registry

    print("\n===== Available LLM Processors =====")
    for name, cls in registry.list_llm_processors().items():
        print("- {}".format(name))

    print("\n===== Available Vision Processors =====")
    for name, cls in registry.list_vision_processors().items():
        print("- {}".format(name))


if __name__ == "__main__":
    sys.exit(main())
