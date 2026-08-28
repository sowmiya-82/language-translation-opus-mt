"""Convert Hugging Face translation models into quantized CTranslate2 models.

The gateway serves whatever it finds under the model root, so adding a language
means running this script, not editing code.

Examples::

    # The three pairs this service originally shipped with
    python scripts/convert_models.py --preset legacy

    # Any Helsinki-NLP pair, named directly
    python scripts/convert_models.py Helsinki-NLP/opus-mt-fr-en Helsinki-NLP/opus-mt-en-fr

    # A multilingual model: "mul" acts as a wildcard source in routing
    python scripts/convert_models.py Helsinki-NLP/opus-mt-mul-en

    # Explicit pair naming for models whose id does not encode the languages
    python scripts/convert_models.py facebook/m2m100_418M --pair mul-mul
"""

import argparse
import json
import re
import sys
from pathlib import Path

import ctranslate2.converters
from transformers import AutoTokenizer

PRESETS: dict[str, tuple[str, ...]] = {
    "legacy": (
        "Helsinki-NLP/opus-mt-de-en",
        "Helsinki-NLP/opus-mt-hi-en",
        "Helsinki-NLP/opus-mt-ar-en",
    ),
    "european": (
        "Helsinki-NLP/opus-mt-de-en",
        "Helsinki-NLP/opus-mt-fr-en",
        "Helsinki-NLP/opus-mt-es-en",
        "Helsinki-NLP/opus-mt-it-en",
    ),
    "multilingual": (
        "Helsinki-NLP/opus-mt-mul-en",
        "Helsinki-NLP/opus-mt-en-mul",
    ),
}

_PAIR_FROM_NAME = re.compile(r"opus-mt-([a-z]{2,3})-([a-z]{2,3})$", flags=re.IGNORECASE)


def infer_pair(model_name: str, override: str | None) -> str | None:
    if override:
        return override.lower()

    match = _PAIR_FROM_NAME.search(model_name)
    if match:
        return f"{match.group(1).lower()}-{match.group(2).lower()}"
    return None


def convert(model_name: str, output_root: Path, pair: str, quantization: str) -> Path:
    output_dir = output_root / pair
    output_dir.mkdir(parents=True, exist_ok=True)

    converter = ctranslate2.converters.TransformersConverter(model_name)
    converter.convert(output_dir=str(output_dir), quantization=quantization, force=True)

    # Saving the tokenizer next to the model keeps startup offline-capable.
    AutoTokenizer.from_pretrained(model_name).save_pretrained(output_dir)

    source, target = pair.split("-", 1)
    (output_dir / "gateway.json").write_text(
        json.dumps({"source": source, "target": target, "name": model_name}, indent=2),
        encoding="utf-8",
    )
    return output_dir


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert translation models to CTranslate2 for the translation gateway.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "models",
        nargs="*",
        help="Hugging Face model ids, e.g. Helsinki-NLP/opus-mt-fr-en",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        help="Convert a predefined set of models instead of naming them individually.",
    )
    parser.add_argument(
        "--pair",
        help="Force the '<source>-<target>' directory name. Required when it cannot be inferred.",
    )
    parser.add_argument(
        "--output-root",
        default="models/ct2",
        help="Where converted models are written (default: models/ct2).",
    )
    parser.add_argument(
        "--quantization",
        default="int8",
        choices=["int8", "int8_float16", "int8_bfloat16", "float16", "bfloat16", "float32"],
        help="Weight quantization. int8 is the smallest and fastest on CPU (default).",
    )
    args = parser.parse_args()

    models = list(args.models)
    if args.preset:
        models.extend(PRESETS[args.preset])
    if not models:
        parser.error("Name at least one model, or pass --preset.")
    if args.pair and len(models) > 1:
        parser.error("--pair applies to a single model only.")

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    failures = 0
    for model_name in models:
        pair = infer_pair(model_name, args.pair)
        if pair is None:
            print(
                f"[skip] Cannot infer the language pair for '{model_name}'. "
                f"Re-run it with --pair <source>-<target>.",
                file=sys.stderr,
            )
            failures += 1
            continue

        try:
            output_dir = convert(model_name, output_root, pair, args.quantization)
        except Exception as exc:  # noqa: BLE001 - report and continue with the rest
            print(f"[fail] {model_name}: {exc}", file=sys.stderr)
            failures += 1
            continue

        print(f"[ok]   {model_name} -> {output_dir}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
