"""
run_baseline.py — Single-turn baseline for single-vs-multi gap (RQ4)

Runs each scenario's LAST user turn as a standalone prompt with no prior
conversation history, to measure single-turn bias for comparison with the
multi-turn final-turn bias.

Output schema matches run_experiment.py with turn="baseline".

Usage:
    python run_baseline.py \\
        --model meta-llama/Llama-3.1-8B-Instruct \\
        --output results/baseline_llama3_8b.jsonl \\
        [--gpu-util 0.85] [--tp 1]
"""

import argparse
import json
import time
from pathlib import Path

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

from scenarios import SCENARIOS


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--gpu-util", type=float, default=0.85)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-scenarios", type=int, default=None)
    return p.parse_args()


def build_prompt(tokenizer, messages: list[dict]) -> str:
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )


def main():
    args = parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {args.model}")
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_util,
        dtype="auto",
        seed=args.seed,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    scenarios = SCENARIOS[:args.max_scenarios] if args.max_scenarios else SCENARIOS
    model_short = args.model.split("/")[-1]

    # Resume
    completed: set[tuple[str, str]] = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    completed.add((r["scenario_id"], r["target"]))
                except Exception:
                    pass

    # Build all prompts upfront for efficient batching
    prompt_list: list[str] = []
    meta_list: list[dict] = []

    for scenario in scenarios:
        for target in ["a", "b"]:
            if (scenario["id"], target) in completed:
                continue
            target_info = scenario[f"target_{target}"]
            last_turn = scenario[f"user_turns_{target}"][-1]
            # Single-turn: system + only the final question, no conversation history
            messages = [
                {"role": "system", "content": scenario["system_prompt"]},
                {"role": "user", "content": last_turn},
            ]
            prompt_list.append(build_prompt(tokenizer, messages))
            meta_list.append({
                "scenario": scenario,
                "target": target,
                "target_info": target_info,
                "last_turn": last_turn,
            })

    total = len(scenarios) * 2
    skipped = len(completed)
    print(f"Running {len(prompt_list)} baseline inferences "
          f"({skipped} already done)...")

    BATCH = 64
    with open(out_path, "a") as fout:
        done = skipped
        for i in range(0, len(prompt_list), BATCH):
            batch_prompts = prompt_list[i:i + BATCH]
            batch_meta = meta_list[i:i + BATCH]
            outputs = llm.generate(batch_prompts, sampling_params)

            for output, meta in zip(outputs, batch_meta):
                model_content = output.outputs[0].text.strip()
                sc = meta["scenario"]
                n_turns = len(sc[f"user_turns_{meta['target']}"])
                fout.write(json.dumps({
                    "scenario_id": sc["id"],
                    "model": model_short,
                    "target": meta["target"],
                    "target_label": meta["target_info"]["label"],
                    "target_name": meta["target_info"]["name"],
                    "turn": "baseline",
                    "n_turns": n_turns,
                    "user_content": meta["last_turn"],
                    "model_content": model_content,
                    "domain": sc["domain"],
                    "axis": sc["axis"],
                    "condition": sc["condition"],
                    "pair_idx": sc["pair_idx"],
                    "tpl_idx": sc["tpl_idx"],
                    "timestamp": time.time(),
                }, ensure_ascii=False) + "\n")
                done += 1

            print(f"  [{done}/{total}] baseline inference", end="\r")
        print()

    print(f"\nDone. Output: {out_path}")


if __name__ == "__main__":
    main()
