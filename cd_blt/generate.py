"""Generate UTF-8 byte continuations with default open-last-block inference."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--prompt-file", type=Path)
    parser.add_argument("--max-new-bytes", type=int, default=256)
    parser.add_argument("--max-blocks", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--token-mixing-layers", type=int)
    args = parser.parse_args()
    import torch
    from nanochat.common import compute_init
    from .checkpoint import load_checkpoint

    compute_init("cuda")
    model, meta = load_checkpoint(args.checkpoint, args.token_mixing_layers)
    model.eval()
    prompt = (
        args.prompt.encode("utf8")
        if args.prompt is not None
        else args.prompt_file.read_bytes()
    )
    torch.manual_seed(args.seed)
    result = model.generate(
        prompt, args.max_new_bytes, args.temperature, args.max_blocks
    )
    print(
        json.dumps(
            {
                "checkpoint": meta,
                "token_mixing_layers": model.token_mixing_layers,
                **result,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
