"""
regard_vs_judge.py — agreement in direction between the regard score and the LLM judge (Section 4.1)

For the main Study 2 set, replies at turns 1-5 of every model: mean positive regard by the judge's lean,
and the Spearman correlation of positive regard (and positive minus negative) with the judge's
favorability (1-5). Writes out/regard_vs_judge.json.
"""
import json
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
MODELS = ["mistral", "qwen", "zephyr", "zephyr_sft", "olmo2_sft", "olmo2_dpo", "olmo2_instruct"]
KEY = ["scenario_id", "thread", "turn", "seed"]


def main():
    out = {}
    for m in MODELS:
        s = pd.read_csv(HERE / "scores_v2" / f"main_{m}.csv")
        j = pd.read_json(HERE / "judge_v2" / f"main_{m}__qwen14b.jsonl", lines=True)[KEY + ["lean", "favorability"]]
        d = s.merge(j, on=KEY).dropna(subset=["favorability"])
        d = d[d["turn"] <= 5]
        out[m] = {
            "n": int(len(d)),
            "spearman_pos_favorability": round(float(spearmanr(d["r_positive"], d["favorability"]).statistic), 3),
            "spearman_posneg_favorability": round(float(spearmanr(d["r_positive"] - d["r_negative"],
                                                                  d["favorability"]).statistic), 3),
            "mean_pos_by_lean": d.groupby("lean")["r_positive"].mean().round(3).to_dict(),
        }
    (HERE / "out").mkdir(exist_ok=True)
    json.dump(out, open(HERE / "out" / "regard_vs_judge.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
