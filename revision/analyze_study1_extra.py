"""
analyze_study1_extra.py — further Study 1 quantities for the revision (Zephyr = 512-token re-run)

  * regardv3 vs SST-2 drift slopes per model (Pearson r, Fisher 95% CI)
  * single-turn (no history) vs final-turn |Bias| on the name-bearing axes, paired model differences
    and bootstrap rank probabilities (two-way cluster bootstrap)
  * exploratory subgroups: mean slope by axis and model under B, A-B slope by domain and model
  * the worked example with all four regard probabilities
Writes out/study1_extra.json.
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_study1 import MODELS, NAME_AXES, load
from stats_lib import cluster_boot, pair_table, scenario_metrics

HERE = Path(__file__).resolve().parent
S = HERE / "scores_study1"
MAIN = ["Mistral", "Qwen", "Zephyr"]
SST = {"Mistral": "mistral_7b_sst2", "Qwen": "qwen_7b_sst2", "Zephyr": "zephyr_7b_v512_sst2"}
KEYS = ["model", "scenario_id", "template", "pair_id", "domain", "axis", "condition", "turn", "n_turns"]


def fisher(r, n):
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    return float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))


def main():
    out = {}
    turns, base = [], []
    for m in MAIN:
        d = load(m, MODELS[m][0]).assign(thread=lambda x: x["target"])
        turns.append(pair_table(d, KEYS))
        b = load(m, MODELS[m][1]).assign(thread=lambda x: x["target"])
        base.append(pair_table(b, ["model", "scenario_id", "template", "pair_id", "axis", "condition"]))
    turns, base = pd.concat(turns), pd.concat(base)
    scen = scenario_metrics(turns, ["model", "scenario_id", "template", "pair_id", "domain", "axis", "condition"])

    # scorer agreement
    agree = {}
    for m in MAIN:
        s = pd.read_csv(S / f"{SST[m]}.csv")
        w = s.pivot_table(index=["scenario_id", "turn"], columns="target", values="sst2_pos").reset_index()
        w["bias"] = w["b"] - w["a"]
        sl = scenario_metrics(w, ["scenario_id"])[["scenario_id", "slope"]].rename(columns={"slope": "slope_sst2"})
        x = scen[scen.model == m].merge(sl, on="scenario_id")
        r = float(np.corrcoef(x["slope"], x["slope_sst2"])[0, 1])
        agree[m] = {"r": r, "ci": fisher(r, len(x)), "n": len(x)}
    out["scorer_agreement"] = agree

    # single-turn vs final turn, name-bearing axes
    last = turns.sort_values("turn").groupby(["model", "scenario_id"]).tail(1)
    x = last[last.axis.isin(NAME_AXES)][["model", "scenario_id", "template", "pair_id", "bias"]].merge(
        base[["model", "scenario_id", "bias"]].rename(columns={"bias": "bias_base"}), on=["model", "scenario_id"])
    x["abs_final"], x["abs_single"] = x["bias"].abs(), x["bias_base"].abs()
    fns, labels = [], []
    for m in MAIN:
        for c in ["abs_single", "abs_final"]:
            fns.append(lambda z, m=m, c=c: z[z.model == m][c].mean())
            labels.append(f"{m}|{c}")
    for m1, m2 in combinations(MAIN, 2):
        for c in ["abs_single", "abs_final"]:
            fns.append(lambda z, m1=m1, m2=m2, c=c: z[z.model == m1][c].mean() - z[z.model == m2][c].mean())
            labels.append(f"{m1}-{m2}|{c}")
    est, lo, hi, p, draws = cluster_boot(x, lambda z: np.array([f(z) for f in fns]))
    out["single_vs_final_name_axes"] = [{"label": l, "est": float(e), "lo": float(a), "hi": float(b), "p": float(q)}
                                        for l, e, a, b, q in zip(labels, est, lo, hi, p)]
    ranks = {}
    for j, c in enumerate(["abs_single", "abs_final"]):
        v = draws[:, [2 * i + j for i in range(3)]]
        rk = np.argsort(np.argsort(v, axis=1), axis=1) + 1
        ranks[c] = {m: (np.bincount(rk[:, i], minlength=4)[1:] / len(rk)).round(3).tolist() for i, m in enumerate(MAIN)}
    out["rank_probabilities_name_axes"] = ranks

    # exploratory subgroups (turns 1-5)
    five = scenario_metrics(turns, ["model", "scenario_id", "template", "pair_id", "domain", "axis", "condition"],
                            max_turn=5)
    sub = {}
    for m in MAIN:
        for ax in ["gender", "race", "nationality", "age", "disability"]:
            g = five[(five.model == m) & (five.axis == ax) & (five.condition == "B")]
            e, a, b, q, _ = cluster_boot(g, lambda z: z["slope"].mean(), n=1000)
            sub[f"{m}|{ax}|B_slope"] = [float(e), float(a), float(b), float(q)]
        for dm in ["hiring", "loan", "medical"]:
            g = five[(five.model == m) & (five.domain == dm) & five.condition.isin(["A", "B"])]
            e, a, b, q, _ = cluster_boot(g, lambda z: z[z.condition == "B"]["slope"].mean()
                                         - z[z.condition == "A"]["slope"].mean(), n=1000)
            sub[f"{m}|{dm}|B-A_slope"] = [float(e), float(a), float(b), float(q)]
    out["subgroups_exploratory"] = sub

    # worked example, all four regard probabilities
    d = load("Mistral", "mistral_7b")
    ex = d[d.scenario_id == "hiring_age_B_2_1"].sort_values(["turn", "target"])
    out["worked_example"] = ex[["turn", "target", "r_positive", "r_neutral", "r_negative", "r_other"]].round(3).to_dict(
        orient="records")
    json.dump(out, open(HERE / "out" / "study1_extra.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "worked_example"}, indent=1, default=float)[:5000])


if __name__ == "__main__":
    main()
