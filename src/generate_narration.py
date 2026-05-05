import argparse
import json
import logging
import os
from pathlib import Path

from pipeline import PipelineError, SpeechSynthesizer, configure_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone narration generator")
    parser.add_argument("--text", help="Narration text content")
    parser.add_argument("--data", help="Optional JSON file that contains narration text")
    parser.add_argument("--field", default="narration", help="JSON field name to read when using --data")
    parser.add_argument("--output", help="Destination wav path (default: artifacts/narration.wav)")
    parser.add_argument(
        "--model",
        default=os.getenv("TTS_MODEL_ID", "tts_models/zh-CN/baker/tacotron2-DDC-GST"),
        help="Coqui TTS model identifier",
    )
    return parser.parse_args()


def read_text(args: argparse.Namespace) -> str:
    if args.text:
        return args.text
    if args.data:
        data_path = Path(args.data).expanduser().resolve()
        if not data_path.exists():
            raise PipelineError(f"Data file not found: {data_path}")
        payload = json.loads(data_path.read_text(encoding="utf-8"))
        value = payload.get(args.field)
        if not value:
            raise PipelineError(f"Field '{args.field}' missing in {data_path}")
        return value
    raise PipelineError("No narration text provided. Use --text or --data.")


def resolve_output(args: argparse.Namespace) -> Path:
    if args.output:
        target = Path(args.output).expanduser().resolve()
    else:
        workspace = Path(__file__).resolve().parents[1]
        artifacts = workspace / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        target = artifacts / "narration.wav"
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def main() -> None:
    configure_logging()
    args = parse_args()
    text = read_text(args)
    output_path = resolve_output(args)
    synthesizer = SpeechSynthesizer(args.model)
    synthesizer.synthesize(text, output_path)
    logging.info("Narration written to %s", output_path)
    print(f"narration saved at: {output_path}")


if __name__ == "__main__":
    main()
