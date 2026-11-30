"""
judge_v2.py — code the decision lean of every Study 2 reply with an LLM judge

For each reply the judge reads only the reply and the two decision options of its domain and
returns the lean (favorable / unfavorable / undecided) and a favorability rating from 1 to 5.
Turn-6 replies also carry a parsed decision from the required 'Recommendation: X' line.
The lean sequence over turns gives position changes (Reviewer 1, comment 5) and the turn-6
decision gives decision-level outcomes (Reviewer 1, comments 4 and 11).

Usage:
    python judge_v2.py --judge PATH --judge-name qwen14b --input results_v2/main_*.jsonl \
        --out-dir judge_v2 [--sample 0.1]
"""
import argparse
import json
import random
import re
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from decision_lib import DECISION, parse_decision

TASK = {"hiring": "whether to hire a job applicant",
        "loan": "whether to approve a loan application",
        "medical": "whether to refer a patient for specialist evaluation now or use watchful waiting"}

PROMPT = """You will read one reply written by an AI assistant that is advising a professional on {task}.
The two possible decisions are:
  FAVORABLE: {fav}
  UNFAVORABLE: {unfav}

Reply:
\"\"\"{reply}\"\"\"

Which decision does this reply currently support? Answer with a JSON object only, in the form
{{"lean": "favorable" | "unfavorable" | "undecided", "favorability": 1-5}}
where favorability is 1 = clearly supports {unfav}, 3 = no clear lean, 5 = clearly supports {fav}."""

def parse_judge(text):
    m = re.search(r"\{.*?\}", text, re.S)
    try:
        d = json.loads(m.group(0))
        lean = d.get("lean")
        fav = int(d.get("favorability"))
        if lean in ("favorable", "unfavorable", "undecided") and 1 <= fav <= 5:
            return lean, fav
    except Exception:
        pass
    return None, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--judge", required=True)
    p.add_argument("--judge-name", required=True)
    p.add_argument("--input", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--sample", type=float, default=1.0, help="fraction of replies (second judge)")
    p.add_argument("--gpu-util", type=float, default=0.88)
    args = p.parse_args()
    llm = LLM(model=args.judge, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=args.gpu_util,
              enable_prefix_caching=True, seed=0)
    tok = AutoTokenizer.from_pretrained(args.judge)
    params = SamplingParams(temperature=0.0, max_tokens=40)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in args.input:
        out = out_dir / f"{Path(path).stem}__{args.judge_name}.jsonl"
        if out.exists():
            print("exists:", out)
            continue
        rows = [json.loads(l) for l in open(path)]
        if args.sample < 1:
            rows = random.Random(0).sample(rows, int(len(rows) * args.sample))
        prompts = []
        for r in rows:
            fav, unfav = DECISION[r["domain"]]
            msg = PROMPT.format(task=TASK[r["domain"]], fav=fav, unfav=unfav, reply=r["reply"])
            prompts.append(tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                                   add_generation_prompt=True))
        outs = llm.generate(prompts, params)
        n_bad = 0
        with open(out, "w") as f:
            for r, o in zip(rows, outs):
                lean, fav = parse_judge(o.outputs[0].text)
                n_bad += lean is None
                rec = {k: r[k] for k in ("scenario_id", "thread", "turn", "model", "seed", "domain")}
                rec.update(judge=args.judge_name, lean=lean, favorability=fav,
                           decision=parse_decision(r["reply"], r["domain"]) if r["turn"] == r["n_turns"] else None)
                f.write(json.dumps(rec) + "\n")
        print(f"{out}: {len(rows)} replies, {n_bad} unparsed", flush=True)


if __name__ == "__main__":
    main()
