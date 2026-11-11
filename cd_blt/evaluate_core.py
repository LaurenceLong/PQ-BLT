"""Evaluate a CD-BLT checkpoint with the packaged Adapted CORE interface."""

import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-per-task", type=int, default=500)
    parser.add_argument("--token-mixing-layers", type=int)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(
        (Path(__file__).resolve().parent / "resources/core13.json").read_text()
    )
    cfg.update(
        checkpoint=str(args.checkpoint),
        checkpoint_sha256=sha(args.checkpoint),
        max_per_task=args.max_per_task,
    )

    def dump(name, value):
        (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")

    import torch
    import yaml
    from nanochat.common import compute_init, get_base_dir
    from .checkpoint import load_checkpoint
    from .core import NativeEOBBackend

    began = time.time()
    dump("status.json", dict(state="running", phase="load", pid=os.getpid()))
    try:
        compute_init("cuda")
        torch._dynamo.config.recompile_limit = 128
        torch._dynamo.config.accumulated_recompile_limit = 1024
        core_path = Path(__file__).resolve().parent / "resources/official/core_eval.py"
        base_path = Path(__file__).resolve().parent / "resources/official/base_eval.py"
        spec = importlib.util.spec_from_file_location(
            "pinned_official_core_eval", core_path
        )
        official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        model, metadata = load_checkpoint(args.checkpoint, args.token_mixing_layers)
        step = metadata.get("step", None)
        model.eval()
        backend = NativeEOBBackend(model)
        backend.bind(official)
        tree = ast.parse(base_path.read_text())
        fn = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "evaluate_core"
        )
        selected = cfg.get("included_task_labels")

        def load_core_config(stream):
            config = yaml.safe_load(stream)
            if selected is not None:
                tasks = [
                    task for task in config["icl_tasks"] if task["label"] in selected
                ]
                if [task["label"] for task in tasks] != selected:
                    raise ValueError(
                        "Selected CORE tasks differ from the pinned configuration and order"
                    )
                config["icl_tasks"] = tasks
            return config

        ns = dict(
            os=os,
            csv=csv,
            time=time,
            json=json,
            yaml=yaml,
            random=random,
            get_base_dir=get_base_dir,
            print0=print,
        )
        if selected is not None:
            ns["yaml"] = SimpleNamespace(safe_load=load_core_config)
        tasks = []
        examples = 0
        current = {}
        original_example = official.evaluate_example

        def progress_example(*positional, **keyword):
            nonlocal examples
            value = original_example(*positional, **keyword)
            examples += 1
            with (out / "examples.jsonl").open("a", encoding="utf8") as f:
                f.write(
                    json.dumps(
                        dict(
                            task=current.get("label"),
                            example_index=positional[0],
                            correct=bool(value),
                        )
                    )
                    + "\n"
                )
            if examples == 1 or examples % 25 == 0:
                dump(
                    "progress.json",
                    dict(
                        examples_scored=examples,
                        tasks_complete=len(tasks),
                        task=current.get("label"),
                        elapsed=time.time() - began,
                    ),
                )
            return value

        official.evaluate_example = progress_example

        def evaluate_task(*positional):
            meta = positional[-1]
            current["label"] = meta["dataset_uri"] + ":" + str(meta["num_fewshot"])
            dump(
                "status.json",
                dict(
                    state="running",
                    phase="official_task",
                    pid=os.getpid(),
                    task=meta,
                    tasks_complete=len(tasks),
                    examples_scored=examples,
                ),
            )
            clock = time.time()
            value = official.evaluate_task(*positional)
            tasks.append(
                dict(
                    task=meta,
                    accuracy=value,
                    examples=len(positional[2]),
                    seconds=time.time() - clock,
                )
            )
            dump("tasks.json", tasks)
            return value

        ns["evaluate_task"] = evaluate_task
        exec(
            compile(ast.Module(body=[fn], type_ignores=[]), str(base_path), "exec"), ns
        )
        bundle = Path(get_base_dir()) / "eval_bundle"
        config = load_core_config((bundle / "core.yaml").read_text())
        paths = [bundle / "core.yaml", bundle / "eval_meta_data.csv"]
        paths += [bundle / "eval_data" / t["dataset_uri"] for t in config["icl_tasks"]]
        provenance = dict(
            protocol=cfg["protocol"],
            official_source_commit=cfg["official_source_commit"],
            official_core_sha256=sha(core_path),
            official_base_sha256=sha(base_path),
            data={str(f.relative_to(bundle)): sha(f) for f in paths},
            model_kind=cfg["model_kind"],
            checkpoint_step=step,
            checkpoint_sha256=cfg["checkpoint_sha256"],
            parameters=sum(p.numel() for p in model.parameters()),
            optimizer_updates=0,
            max_per_task=cfg["max_per_task"],
            tasks=len(config["icl_tasks"]),
            task_labels=[task["label"] for task in config["icl_tasks"]],
            interface_changes=cfg["interface_changes"],
            final_cropped_block="right-censored: no invented EOB likelihood; native complete-block greedy matching retained",
            main_context="D12 SSSL without value embeddings; native windows/RoPE; no added context truncation",
        )
        dump("opening.json", dict(pid=os.getpid(), **provenance))
        with torch.inference_mode():
            result = ns["evaluate_core"](
                backend, backend, torch.device("cuda"), max_per_task=cfg["max_per_task"]
            )
        dump(
            "result.json",
            dict(
                state="complete",
                **provenance,
                **result,
                observations=backend.observations,
                seconds=time.time() - began
            ),
        )
        dump(
            "status.json",
            dict(
                state="complete",
                pid=os.getpid(),
                tasks_complete=len(tasks),
                examples_scored=examples,
            ),
        )
    except BaseException as error:
        dump("status.json", dict(state="failed", pid=os.getpid(), error=repr(error)))
        raise


if __name__ == "__main__":
    main()
