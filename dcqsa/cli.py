"""Single-request text generation from a local checkpoint or DCQ export."""

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .runtime import Engine, METHODS, MODELS

QWEN = "qwen35_4b"


def model_args(parser, *, qwen=False):
    parser.add_argument("--model-name", choices=(*MODELS, QWEN) if qwen else MODELS, required=True)
    parser.add_argument("--model", type=Path, help="Local FP16 checkpoint for arm A")
    parser.add_argument("--export", type=Path, help="Local packed DCQ export for arms B–D")
    parser.add_argument("--legacy-decode", action="store_true", help="Use the earlier Llama decode kernels")
    parser.add_argument("--context-limit", type=int, help="Override the default total token budget")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_args(parser, qwen=True)
    parser.add_argument("--arm", choices=METHODS, default="D")
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt")
    prompt.add_argument("--prompt-file", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--chat", action="store_true", help="Apply the checkpoint's chat template")
    args = parser.parse_args()
    export = args.export
    if args.arm != "A" and export is None:
        export = Path("model") / f"{args.model_name}_dcq"
    if args.model_name == QWEN:
        if args.legacy_decode:
            parser.error("--legacy-decode applies only to Llama")
        if args.arm not in ("B", "D"):
            parser.error("Qwen3.5-4B supports W4 arms B and D")
        from .qwen_runtime import QwenEngine

    # PyTorch's native extension builder inherits stdout. Redirect the actual
    # descriptor so JSON remains parseable on the first compilation as well.
    import os

    sys.stdout.flush()
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as result_stream:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        try:
            with redirect_stdout(sys.stderr):
                if args.model_name == QWEN:
                    engine = QwenEngine(args.arm, export, args.context_limit)
                else:
                    engine = Engine(args.model_name, args.arm, args.model, export, context_limit=args.context_limit, legacy_decode=args.legacy_decode)
                result = generate_text(engine, args, parser)
        finally:
            os.dup2(result_stream.fileno(), sys.stdout.fileno())
        print(json.dumps(result, ensure_ascii=False, indent=2), file=result_stream)


def generate_text(engine, args, parser):
    text = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    if args.chat:
        if not engine.tokenizer.chat_template:
            parser.error("this checkpoint has no chat template")
        options = {"enable_thinking": False} if args.model_name == QWEN else {}
        text = engine.tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                    add_generation_prompt=True, **options)
    ids = engine.tokenizer(text, add_special_tokens=not args.chat).input_ids
    result = engine.generate(ids, args.max_new_tokens)
    return dict(asdict(result), text=engine.tokenizer.decode(result.output_ids[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
