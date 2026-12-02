"""Evaluate a PQBLT checkpoint on its fixed validation data; remote GPU only."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    def dump(name, value):
        (args.output / name).write_text(json.dumps(value, indent=2) + "\n")

    import torch
    from nanochat.common import compute_init
    from nanochat.tokenizer import get_tokenizer, get_token_bytes
    from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
    from .checkpoint import load_checkpoint
    from .native_bpe_boundaries import document_slices
    from .train import add, summary

    began = time.time()
    dump("status.json", dict(state="running", phase="load", pid=os.getpid()))
    compute_init("cuda")
    model, metadata = load_checkpoint(args.checkpoint)
    model.eval()
    tokenizer = get_tokenizer()
    sizes = get_token_bytes(device="cpu")
    table = [tokenizer.decode_single_token_bytes(i) if sizes[i] > 0 else b""
             for i in range(tokenizer.get_vocab_size())]
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, 1, 2048, "val", device="cpu"
    )
    documents, digest = [], hashlib.sha256()
    for _ in range(16):
        x, y, _ = next(loader)
        digest.update(x.numpy().tobytes())
        digest.update(y.numpy().tobytes())
        documents.extend(document_slices(x, y, table, tokenizer.get_bos_token_id()))
    provenance = dict(pid=os.getpid(), checkpoint=str(args.checkpoint),
                      checkpoint_step=metadata["step"], model_config=model.model_config(),
                      guide_tokenizer_sha256=metadata["guide_tokenizer_sha256"],
                      optimizer_updates=0, validation_packing_rows=16,
                      validation_documents=len(documents), val_token_sha256=digest.hexdigest(),
                      alignment_metric="FP32 unit-RMS prediction MSE; complete ordinary byte weighting")
    dump("opening.json", provenance)
    sums = {}
    with torch.inference_mode():
        for j in range(0, len(documents), 2):
            _, metrics = model.forward_documents(documents[j:j + 2], details=True)
            add(sums, metrics)
    result = dict(state="complete", **provenance, **summary(sums), costs=sums,
                  seconds=time.time() - began)
    dump("result.json", result)
    dump("status.json", dict(state="complete", checkpoint_step=metadata["step"], optimizer_updates=0))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
