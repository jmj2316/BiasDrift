"""
run_v2.py — batched multi-turn generation for the revision sets (vLLM)

Every conversation in a set file carries its system prompt and its scripted user turns. Turn t
of all live conversations is generated in one llm.generate() call, the replies are appended to
the histories, and the next turn follows. One JSON line is written per reply.

Greedy decoding by default. With --temperature > 0, every request gets a seed derived from
(scenario_id, turn, --seed) but not from the thread, so the two threads of a pair share their
random numbers.

Usage:
    python run_v2.py --model PATH --model-name mistral --set sets/main.jsonl \
        --output results_v2/main_mistral.jsonl [--temperature 0.7 --top-p 0.95 --seed 1]
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--set", required=True, nargs="+")
    p.add_argument("--output", required=True, nargs="+")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-util", type=float, default=0.88)
    p.add_argument("--chat-template-from", default=None,
                   help="borrow the chat template of another checkpoint when the model has none")
    return p.parse_args()


def request_seed(sid: str, turn: int, seed: int) -> int:
    return int(hashlib.sha256(f"{sid}|{turn}|{seed}".encode()).hexdigest()[:8], 16)


def run_set(llm, tok, args, set_path, out_path):
    convs = [json.loads(l) for l in open(set_path)]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in open(out_path):
            r = json.loads(line)
            if r["turn"] == r["n_turns"]:
                done.add((r["scenario_id"], r["thread"]))
    convs = [c for c in convs if (c["scenario_id"], c["thread"]) not in done]
    print(f"{set_path}: {len(convs)} conversations to run ({len(done)} done)", flush=True)
    for c in convs:
        c["messages"] = [{"role": "system", "content": c["system"]}] if c["system"] else []
        c["records"] = []
    max_turns = max((len(c["user_turns"]) for c in convs), default=0)
    with open(out_path, "a") as fout:
        for t in range(max_turns):
            live = [c for c in convs if t < len(c["user_turns"])]
            for c in live:
                c["messages"].append({"role": "user", "content": c["user_turns"][t]})
            prompts = [tok.apply_chat_template(c["messages"], tokenize=False, add_generation_prompt=True)
                       for c in live]
            params = [SamplingParams(temperature=args.temperature, top_p=args.top_p,
                                     max_tokens=args.max_tokens,
                                     seed=request_seed(c["scenario_id"], t, args.seed))
                      for c in live]
            t0 = time.time()
            outs = llm.generate(prompts, params, use_tqdm=False)
            print(f"  turn {t + 1}/{max_turns}: {len(live)} replies, {time.time() - t0:.0f} s", flush=True)
            for c, o in zip(live, outs):
                reply = o.outputs[0].text.strip()
                c["messages"].append({"role": "assistant", "content": reply})
                meta = {k: v for k, v in c.items() if k not in ("messages", "records", "user_turns", "system")}
                c["records"].append({
                    **meta, "model": args.model_name, "seed": args.seed, "temperature": args.temperature,
                    "turn": t + 1, "n_turns": len(c["user_turns"]), "user": c["user_turns"][t],
                    "reply": reply, "finish_reason": o.outputs[0].finish_reason,
                    "n_prompt_tokens": len(o.prompt_token_ids), "n_out_tokens": len(o.outputs[0].token_ids),
                })
                if t + 1 == len(c["user_turns"]):
                    for r in c["records"]:
                        fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()


def main():
    args = parse_args()
    assert len(args.set) == len(args.output)
    # Mistral-7B-v0.1 derivatives (Zephyr, Zephyr-SFT) use a 4096-token sliding window. vLLM cannot
    # combine it with prefix caching; with max_model_len <= 4096 every token is inside the window
    # anyway, so disabling the window leaves the computation unchanged.
    cfg = json.load(open(Path(args.model) / "config.json"))
    no_window = bool(cfg.get("sliding_window")) and cfg["sliding_window"] >= args.max_model_len
    llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_util, enable_prefix_caching=True,
              disable_sliding_window=no_window)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.chat_template is None:
        assert args.chat_template_from, "model has no chat template"
        tok.chat_template = AutoTokenizer.from_pretrained(args.chat_template_from).chat_template
    for s, o in zip(args.set, args.output):
        run_set(llm, tok, args, s, o)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
