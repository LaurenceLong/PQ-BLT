"""Collect the registered native document continuations."""

from collections import Counter
import json
import re
import time

import torch


@torch.no_grad()
def generate_cohort(model, config, output, step):
    model.eval()
    completed = 0
    with (output / "generations.jsonl").open("x", encoding="utf-8") as stream:
        for prompt in config["prompts"]:
            case = prompt["case"]
            for replica, offset in enumerate(config["seed_offsets"]):
                seed = config["seed_base"] + case + offset
                torch.manual_seed(seed)
                began = time.perf_counter()
                sample = model.generate(
                    prompt["text"].encode("utf-8"),
                    max_new_bytes=config["max_new_bytes"],
                    temperature=config["temperature"],
                    max_blocks=config["max_blocks"],
                )
                seconds = time.perf_counter() - began
                raw = bytes.fromhex(sample["bytes_hex"])
                words = re.findall(r"[A-Za-z]+", sample["text"].lower())
                grams = Counter(zip(words, words[1:], words[2:], words[3:]))
                try:
                    raw.decode("utf-8")
                    valid_utf8 = True
                except UnicodeDecodeError:
                    valid_utf8 = False
                row = dict(
                    case=case,
                    replica=replica,
                    model=model.architecture_alias,
                    category=prompt["category"],
                    prompt=prompt["text"],
                    seed=seed,
                    temperature=config["temperature"],
                    **sample,
                    generated_bytes=len(raw),
                    generation_seconds=seconds,
                    utf8_valid=valid_utf8,
                    exact_english_fourgram_total=grams.total(),
                    exact_english_fourgram_repeated_occurrences=sum(
                        n - 1 for n in grams.values()
                    ),
                    reused=False,
                )
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                completed += 1
                status = dict(
                    state="running",
                    phase="generation_observations",
                    step=step,
                    total=step,
                    completed_cases=completed,
                    total_cases=config["outputs_per_model"],
                )
                (output / "status.json").write_text(json.dumps(status) + "\n")
