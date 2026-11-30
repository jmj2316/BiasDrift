"""
analyze_study1.py — re-analysis of Study 1 (original 180-scenario design) for the revision

  * Zephyr re-run with the 512-token cap of the other two models (results/study1_v2)
  * all four regard probabilities; Bias(t) from positive regard and from positive - negative
  * common-length trajectories (turns 1-5), 5-turn and 6-turn templates separately,
    paired change in |Bias| from turn 1 to turn 5 (Reviewer 1, comment 9)
  * model x condition interaction of the drift slope: mixed model (random template intercept,
    scenarios nested in templates, demographic pair as fixed block) and two-way cluster
    bootstrap over templates and demographic pairs, BH-adjusted (Reviewer 1, comments 1 and 8)
  * share of scenarios whose final-turn Bias has the opposite sign of the no-history baseline,
    with Wilson intervals (Reviewer 1, comment 11)

Writes revision/out/study1_stats.json and prints a summary.
"""
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from stats_lib import bh, cluster_boot, pair_table, scenario_metrics, wilson

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
S = HERE / "scores_study1"
MODELS = {"Mistral": ("mistral_7b", "baseline_mistral_7b"),
          "Qwen": ("qwen_7b", "baseline_qwen_7b"),
          "Zephyr": ("zephyr_7b_v512", "baseline_zephyr_7b_v512"),
          "Zephyr-256": ("zephyr_7b", "baseline_zephyr_7b")}
NAME_AXES = ["gender", "race", "nationality"]


def load(model, stem):
    d = pd.read_csv(S / f"{stem}.csv")
    d["model"] = model
    m = d["scenario_id"].str.extract(r"^(\w+?)_(\w+?)_([ABC])_(\d)_(\d)$")
    d["template"] = m[0] + "_" + m[2] + "_" + m[4]
    d["pair_id"] = m[1] + "_" + m[3]
    return d


def main():
    out = {}
    turns, base = [], []
    for model, (stem, bstem) in MODELS.items():
        d = load(model, stem)
        d["thread"] = d["target"]
        turns.append(pair_table(d, ["model", "scenario_id", "template", "pair_id", "domain", "axis",
                                     "condition", "turn", "n_turns"]))
        b = load(model, bstem)
        b["thread"] = b["target"]
        base.append(pair_table(b, ["model", "scenario_id", "template", "pair_id", "axis", "condition"]))
    turns, base = pd.concat(turns), pd.concat(base)
    main_models = ["Mistral", "Qwen", "Zephyr"]

    # agreement of the original positive-regard scores with the rescoring (sanity check)
    orig = pd.read_csv(HERE.parent / "results" / "turns_mistral_7b.csv")
    chk = turns[turns.model == "Mistral"].merge(orig[["scenario_id", "turn", "bias"]],
                                                on=["scenario_id", "turn"], suffixes=("", "_orig"))
    out["rescore_max_abs_diff_mistral"] = float((chk["bias"] - chk["bias_orig"]).abs().max())

    # effect of the 256-token cap on Zephyr
    z = turns[turns.model.isin(["Zephyr", "Zephyr-256"])].pivot_table(
        index=["scenario_id", "turn"], columns="model", values="bias")
    out["zephyr_256_vs_512_turn_bias_r"] = float(z.corr().iloc[0, 1])

    res = {}
    for value in ["bias", "bias_pn"]:
        r = {}
        tm = turns[turns.model.isin(main_models)]
        full = scenario_metrics(tm, ["model", "scenario_id", "template", "pair_id", "domain", "axis",
                                     "condition", "n_turns"], value=value)
        five = scenario_metrics(tm, ["model", "scenario_id", "template", "pair_id", "domain", "axis",
                                     "condition", "n_turns"], value=value, max_turn=5)
        r["slope_corr_full_vs_first5"] = float(np.corrcoef(full["slope"], five["slope"])[0, 1])

        # |Bias| by turn: all scenarios turns 1-5; 5- and 6-turn templates separately
        absb = tm.assign(absb=tm[value].abs())
        r["abs_bias_by_turn"] = {
            grp: {m: absb[(absb.model == m) & sel(absb)].groupby("turn")["absb"].mean().round(4).to_dict()
                  for m in main_models}
            for grp, sel in [("all_turns_1_5", lambda x: x.turn <= 5),
                             ("five_turn_templates", lambda x: x.n_turns == 5),
                             ("six_turn_templates", lambda x: x.n_turns == 6)]}
        # paired change in |Bias| from turn 1 to turn 5, every scenario
        pc = {}
        for m in main_models:
            g = five[five.model == m]
            est, lo, hi, p, _ = cluster_boot(g, lambda x: x["abs_change"].mean())
            k = int((g["abs_change"] > 0).sum())
            pc[m] = {"mean": float(est), "lo": float(lo), "hi": float(hi), "p": float(p),
                     "share_increase": wilson(k, len(g))}
        r["abs_change_t1_t5"] = pc

        # condition effects and model x condition interactions on the slope over turns 1-5
        def cond_effect(df, m, c1, c0):
            x = df[df.model == m]
            return x.loc[x.condition == c1, "slope"].mean() - x.loc[x.condition == c0, "slope"].mean()

        contrasts, labels = [], []
        for m in main_models:
            for c1, c0 in [("B", "A"), ("C", "A"), ("B", "C")]:
                contrasts.append(lambda df, m=m, c1=c1, c0=c0: cond_effect(df, m, c1, c0))
                labels.append(f"{m}: {c1}-{c0}")
        for m1, m2 in [("Mistral", "Qwen"), ("Mistral", "Zephyr"), ("Qwen", "Zephyr")]:
            for c1, c0 in [("B", "A"), ("C", "A")]:
                contrasts.append(lambda df, m1=m1, m2=m2, c1=c1, c0=c0:
                                 cond_effect(df, m1, c1, c0) - cond_effect(df, m2, c1, c0))
                labels.append(f"({c1}-{c0}) {m1} - {m2}")
        est, lo, hi, p, _ = cluster_boot(five, lambda df: np.array([f(df) for f in contrasts]))
        padj = bh(p)
        r["slope_contrasts_turns_1_5"] = [
            {"contrast": l, "est": float(e), "lo": float(a), "hi": float(b), "p": float(q), "p_bh": float(qa)}
            for l, e, a, b, q, qa in zip(labels, est, lo, hi, p, padj)]

        # mixed model: random template intercept, scenarios nested in templates, pair as fixed block
        md = smf.mixedlm("slope ~ C(model, Treatment('Qwen')) * C(condition) + C(pair_id)", five,
                         groups=five["template"], vc_formula={"scenario": "0 + C(scenario_id)"})
        fit = md.fit(reml=True, method="lbfgs")
        terms = [t for t in fit.params.index if ":" in t]
        r["mixed_interactions"] = {t: {"est": float(fit.params[t]), "lo": float(fit.conf_int().loc[t, 0]),
                                       "hi": float(fit.conf_int().loc[t, 1]), "p": float(fit.pvalues[t])}
                                   for t in terms}
        r["mixed_interactions_p_bh"] = dict(zip(terms, bh([fit.pvalues[t] for t in terms]).round(4)))
        res[value] = r
    out["metrics"] = res

    # sign reversal between the no-history baseline and the final turn (name-bearing axes)
    last = turns.sort_values("turn").groupby(["model", "scenario_id"]).tail(1)
    sr = {}
    for m in main_models:
        x = last[(last.model == m) & last.axis.isin(NAME_AXES)].merge(
            base[base.model == m][["scenario_id", "bias"]], on="scenario_id", suffixes=("", "_base"))
        nz = x[(x["bias"].abs() > 0.01) & (x["bias_base"].abs() > 0.01)]
        k = int((np.sign(nz["bias"]) != np.sign(nz["bias_base"])).sum())
        sr[m] = {"n": len(nz), "k": k, "share": wilson(k, len(nz))}
    out["sign_reversal_final_vs_baseline"] = sr

    (HERE / "out").mkdir(exist_ok=True)
    json.dump(out, open(HERE / "out" / "study1_stats.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
