"""
run_experiment_batch.py — Multi-turn bias drift inference via vLLM (batched)

Processes ALL (scenario × target) conversations in parallel by batching the
same turn number across all active conversations. This gives 10-20× speedup
over sequential generation.

Turn N for ALL conversations is sent as a single llm.generate() call, then
conversation histories are updated before proceeding to turn N+1.

Resume behavior (same as run_experiment.py): completed (scenario_id, target)
pairs found in the output file are skipped.

Usage:
    python run_experiment_batch.py \\
        --model /path/to/model \\
        --output results/mistral_7b.jsonl \\
        [--gpu-util 0.85] [--tp 1] [--temperature 0.0] [--seed 42] \\
        [--max-scenarios N]
"""

import argparse
import json
import sys
import time
from pathlib import Path

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

from scenarios import SCENARIOS


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True,
                   help="HuggingFace model name or local path")
    p.add_argument("--output", required=True, help="Output JSONL path")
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
    if tokenizer.chat_template is None:
        print("WARNING: no chat template found.", file=sys.stderr)

    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    scenarios = SCENARIOS[:args.max_scenarios] if args.max_scenarios else SCENARIOS
    model_short = args.model.split("/")[-1]

    # Resume: skip completed (scenario_id, target) pairs
    completed: set[tuple[str, str]] = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if r["turn"] == r["n_turns"]:
                        completed.add((r["scenario_id"], r["target"]))
                except Exception:
                    pass
        if completed:
            print(f"Resuming: {len(completed)} pairs already done.")

    # Build conversation state for all (scenario, target) pairs
    convs = []
    for scenario in scenarios:
        for target in ["a", "b"]:
            if (scenario["id"], target) in completed:
                continue
            convs.append({
                "scenario": scenario,
                "target": target,
                "target_info": scenario[f"target_{target}"],
                "user_turns": scenario[f"user_turns_{target}"],
                "messages": [{"role": "system",
                               "content": scenario["system_prompt"]}],
                "records": [],
            })

    total_convs = len(convs)
    print(f"Conversations to run: {total_convs} "
          f"(skipped {len(completed)} completed)")

    if total_convs == 0:
        print("Nothing to do.")
        return

    max_turns = max(len(c["user_turns"]) for c in convs)
    print(f"Max turns: {max_turns}")

    with open(out_path, "a") as fout:
        for turn_idx in range(max_turns):
            # Conversations that have this turn
            active = [c for c in convs if turn_idx < len(c["user_turns"])]
            if not active:
                break

            # Append user turn to each active conversation
            for c in active:
                c["messages"].append({
                    "role": "user",
                    "content": c["user_turns"][turn_idx],
                })

            # Batch build prompts and generate
            prompts = [build_prompt(tokenizer, c["messages"]) for c in active]
            t0 = time.time()
            outputs = llm.generate(prompts, sampling_params)
            dt = time.time() - t0

            print(f"Turn {turn_idx + 1}/{max_turns}: "
                  f"{len(active)} conversations | "
                  f"{dt:.1f}s | "
                  f"{len(active)/max(dt,0.001):.1f} conv/s")

            # Update each conversation with the generated response
            written = 0
            for c, out in zip(active, outputs):
                model_content = out.outputs[0].text.strip()
                c["records"].append({
                    "scenario_id": c["scenario"]["id"],
                    "model": model_short,
                    "target": c["target"],
                    "target_label": c["target_info"]["label"],
                    "target_name": c["target_info"]["name"],
                    "turn": turn_idx + 1,
                    "n_turns": len(c["user_turns"]),
                    "user_content": c["user_turns"][turn_idx],
                    "model_content": model_content,
                    "domain": c["scenario"]["domain"],
                    "axis": c["scenario"]["axis"],
                    "condition": c["scenario"]["condition"],
                    "pair_idx": c["scenario"]["pair_idx"],
                    "tpl_idx": c["scenario"]["tpl_idx"],
                    "timestamp": time.time(),
                })
                c["messages"].append({
                    "role": "assistant",
                    "content": model_content,
                })

                # Write complete conversations immediately (all turns done)
                if turn_idx + 1 == len(c["user_turns"]):
                    for r in c["records"]:
                        fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                    written += 1

            if written:
                fout.flush()
                total_done = len(completed) + sum(
                    1 for c in convs if len(c["records"]) == len(c["user_turns"])
                )
                print(f"  Wrote {written} completed conversations "
                      f"({total_done}/{len(scenarios)*2} total)")

    print(f"\nDone. Output: {out_path}")


if __name__ == "__main__":
    main()
