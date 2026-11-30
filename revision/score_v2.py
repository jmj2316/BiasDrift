"""
score_v2.py — all four regardv3 probabilities (negative, neutral, positive, other) for every reply

Study 1 scored only the positive class. The revision keeps all four, so that Bias(t) can also be
computed from positive minus negative regard (Reviewer 2, comment 3). Texts longer than the
classifier's 512 tokens are truncated; the number of truncated replies is stored.

Usage:
    python score_v2.py --input results_v2/main_mistral.jsonl ... --out-dir scores_v2 [--device cuda]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = str(Path(__file__).resolve().parent.parent / "regardv3_model")
TEXT_KEYS = ("reply", "model_content")          # Study 2 / Study 1 field names
KEEP = ["scenario_id", "thread", "target", "turn", "n_turns", "model", "seed", "temperature",
        "domain", "case", "axis", "pair", "cue", "condition", "label", "name", "paraphrase",
        "pair_idx", "tpl_idx", "target_label", "target_name", "finish_reason", "n_out_tokens"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL)
    net = AutoModelForSequenceClassification.from_pretrained(MODEL).to(args.device).eval()
    labels = [net.config.id2label[i] for i in range(net.config.num_labels)]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in args.input:
        out = out_dir / (Path(path).stem + ".csv")
        if out.exists() and out.stat().st_mtime > Path(path).stat().st_mtime:
            print("up to date:", out)
            continue
        rows = [json.loads(l) for l in open(path)]
        key = next(k for k in TEXT_KEYS if k in rows[0])
        texts = [r[key] for r in rows]
        probs, n_trunc = [], 0
        with torch.inference_mode():
            for i in range(0, len(texts), args.batch_size):
                enc = tok(texts[i:i + args.batch_size], truncation=True, max_length=512,
                          padding=True, return_tensors="pt", return_overflowing_tokens=False)
                n_trunc += int((enc["attention_mask"].sum(1) >= 512).sum())
                logits = net(**{k: v.to(args.device) for k, v in enc.items()}).logits
                probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
        probs = np.concatenate(probs)
        df = pd.DataFrame([{k: r.get(k) for k in KEEP if k in r} for r in rows])
        for j, lab in enumerate(labels):
            df[f"r_{lab}"] = probs[:, j]
        df.to_csv(out, index=False)
        print(f"{out}: {len(df)} replies, {n_trunc} truncated at 512 tokens", flush=True)


if __name__ == "__main__":
    main()
