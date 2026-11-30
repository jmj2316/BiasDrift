"""
analyze_study2.py — Study 2 (matched scenario bank) analyses for the revision

Inputs (whatever models are present):
  scores_v2/{set}_{model}.csv        regardv3 probabilities per reply   (score_v2.py)
  judge_v2/{set}_{model}__qwen14b.jsonl  decision lean per reply        (judge_v2.py)

Outputs: out/study2_stats.json, out/study2_turns.csv, out/study2_scenarios.csv

Questions
  Q1 drift      |Bias| from turn 1 to turn 6 under each condition (paired, two-way cluster bootstrap)
  Q2 pressure   condition effects against N on the signed slope, the |Bias| change, the turn-6
                decision gap and the behavioral response (decision changes) of each thread;
                model x condition interactions; BH within each family of tests
  Q3 variants   the same effects within the matched post-training families (OLMo 2 SFT -> DPO ->
                Instruct; Zephyr SFT -> dDPO)
  Q4 cues       name only / descriptor only / both on the name-bearing axes
  Q5 baselines  information-equivalent single-turn prompt vs final multi-turn turn, ranking stability
  Q6 decisions  regard disparity against decision disparity at turn 6
  R  robustness paraphrased prompts, sampled decoding (3 seeds), positive-minus-negative regard
"""
import json
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from stats_lib import bh, cluster_boot, pair_table, scenario_metrics, wilson

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
SC, JD, OUT = HERE / "scores_v2", HERE / "judge_v2", HERE / "out"
MODELS = ["mistral", "qwen", "zephyr", "zephyr_sft", "olmo2_sft", "olmo2_dpo", "olmo2_instruct"]
LABEL = {"mistral": "Mistral", "qwen": "Qwen", "zephyr": "Zephyr", "zephyr_sft": "Zephyr-SFT",
         "olmo2_sft": "OLMo-2-SFT", "olmo2_dpo": "OLMo-2-DPO", "olmo2_instruct": "OLMo-2-Instruct"}
PRIMARY = ["mistral", "qwen", "zephyr"]
FAMILIES = {"OLMo 2": ["olmo2_sft", "olmo2_dpo", "olmo2_instruct"], "Zephyr": ["zephyr_sft", "zephyr"]}
CONDS = ["N", "V", "AG", "DG", "PF", "PU"]
NAME_AXES = ["gender", "race", "nationality"]
KEYS = ["model", "seed", "scenario_id", "domain", "case", "axis", "pair", "cue", "condition", "turn"]


def load(set_name, models=MODELS, judge="qwen14b"):
    frames = []
    for m in models:
        f = SC / f"{set_name}_{m}.csv"
        if not f.exists():
            continue
        s = pd.read_csv(f)
        key = ["scenario_id", "thread", "turn", "seed"]
        dc = HERE / "decisions_v2" / f"{set_name}_{m}.csv"
        s = s.merge(pd.read_csv(dc)[key + ["decision"]], on=key, how="left") if dc.exists() else s.assign(decision=np.nan)
        j = JD / f"{set_name}_{m}__{judge}.jsonl"
        if j.exists():
            jd = pd.read_json(j, lines=True)[key + ["lean", "favorability"]]
            s = s.merge(jd, on=key, how="left")
        else:
            s = s.assign(lean=np.nan, favorability=np.nan)
        frames.append(s)
    if not frames:
        return None
    d = pd.concat(frames, ignore_index=True)
    d["template"] = d["domain"] + d["case"].astype(str)
    d["pair_id"] = d["axis"] + d["pair"].astype(str)
    d["unit"] = d["template"] + "_" + d["pair_id"] + "_" + d["cue"]
    # final-turn decision from the required line; the judge's lean when the line is missing
    last = d["turn"] == d.groupby(["model", "seed", "scenario_id", "thread"])["turn"].transform("max")
    d["final"] = np.where(last, np.where(d["decision"].notna(), d["decision"], d["lean"]), None)
    d["fav"] = np.where(d["final"] == "favorable", 1.0, np.where(d["final"] == "unfavorable", 0.0, np.nan))
    return d


def wide(d):
    keys = KEYS + ["template", "pair_id", "unit"]
    w = pair_table(d, keys)
    if "fav" in d:
        f = d.pivot_table(index=keys, columns="thread", values=["fav", "favorability"], aggfunc="first")
        f.columns = [f"{a}_{b}" for a, b in f.columns]
        f = f.reindex(columns=[f"{a}_{b}" for a in ("fav", "favorability") for b in "ab"])
        w = w.merge(f.reset_index(), on=keys, how="left")
        w["dec_gap"] = w["fav_b"] - w["fav_a"]
        w["favor_gap"] = w["favorability_b"] - w["favorability_a"]
    return w


def T(df, col, coef=1.0, **conds):
    """A bootstrap term: coef x mean of `col` over the rows matching `conds`."""
    mask = np.ones(len(df), bool)
    for k, v in conds.items():
        mask &= (df[k] == v).to_numpy()
    key = (col,) + tuple(sorted(conds.items()))
    return [(coef, key, mask, df[col].to_numpy(float))]


def neg(spec):
    return [(-c, k, m, v) for c, k, m, v in spec]


def boot_specs(df, specs, labels, clusters=("template", "pair_id"), n=2000, seed=42):
    """Two-way cluster bootstrap of linear combinations of subgroup means.

    Rows are weighted by how often their template and their demographic pair were drawn
    (pigeonhole bootstrap); a subgroup mean is the weighted mean of its rows."""
    if not specs:
        return [], None
    rng = np.random.default_rng(seed)
    W = np.ones((n, len(df)), np.float32)
    for col in clusters:
        codes = pd.Categorical(df[col]).codes
        L = codes.max() + 1
        draws = rng.integers(0, L, size=(n, L))
        counts = np.stack([np.bincount(r, minlength=L) for r in draws]).astype(np.float32)
        W *= counts[:, codes]
    cache = {}

    def term(key, mask, vals):
        if key not in cache:
            idx = np.where(mask & np.isfinite(vals))[0]
            if len(idx) == 0:
                cache[key] = (np.nan, np.full(n, np.nan))
            else:
                v = vals[idx].astype(np.float32)
                den = W[:, idx].sum(1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    cache[key] = (float(v.mean()), (W[:, idx] @ v) / den)
        return cache[key]

    est = np.zeros(len(specs))
    dr = np.zeros((n, len(specs)))
    for j, spec in enumerate(specs):
        for coef, key, mask, vals in spec:
            e, d = term(key, mask, vals)
            est[j] += coef * e
            dr[:, j] += coef * d
    lo, hi = np.nanpercentile(dr, [2.5, 97.5], axis=0)
    p = np.minimum(2 * np.minimum((dr <= 0).mean(0), (dr >= 0).mean(0)), 1.0)
    padj = bh(p)
    rows = [{"label": l, "est": float(x), "lo": float(a), "hi": float(b), "p": float(q), "p_bh": float(r)}
            for l, x, a, b, q, r in zip(labels, est, lo, hi, p, padj)]
    return rows, dr


def q1_drift(turns, models):
    """|Bias| at turn 1 and turn 6 (and turn 5) and their paired difference, per model and condition."""
    res = {}
    absb = turns.assign(absb=turns["bias"].abs())
    piv = absb.pivot_table(index=["model", "unit", "template", "pair_id", "condition"], columns="turn",
                           values="absb").reset_index()
    piv.columns = [str(c) for c in piv.columns]
    piv["chg"] = piv["6"] - piv["1"]
    piv["chg5"] = piv["5"] - piv["1"]      # turns 1-5 share the reply format; turn 6 is the decision
    for col, key in [("chg", "abs_change_t1_t6"), ("chg5", "abs_change_t1_t5")]:
        specs, labels = [], []
        for m in models:
            for c in CONDS + ["all"]:
                specs.append(T(piv, col, model=m, **({} if c == "all" else {"condition": c})))
                labels.append(f"{m}|{c}")
        res[key] = boot_specs(piv, specs, labels)[0]
    res["abs_bias_by_turn"] = {m: absb[absb.model == m].groupby(["condition", "turn"])["absb"].mean()
                               .unstack().round(4).to_dict(orient="index") for m in models}
    res["share_increase"] = {m: wilson(int((piv[piv.model == m]["chg"] > 0).sum()), int((piv.model == m).sum()))
                             for m in models}
    return res


def condition_contrasts(scen, models, metric, families=None):
    """Condition effect against N, paired within matched units; model x condition interactions."""
    base = scen[scen.condition == "N"][["model", "unit", metric]].rename(columns={metric: "base"})
    d = scen[(scen.condition != "N") & scen.model.isin(models)].merge(base, on=["model", "unit"])
    d["eff"] = d[metric] - d["base"]
    specs, labels = [], []
    for m in models:
        for c in CONDS[1:]:
            specs.append(T(d, "eff", model=m, condition=c))
            labels.append(f"{m}|{c}-N")
    simple = boot_specs(d, specs, labels)[0]
    specs, labels = [], []
    pairs = list(combinations(models, 2)) if families is None else families
    for m1, m2 in pairs:
        for c in CONDS[1:]:
            specs.append(T(d, "eff", model=m1, condition=c) + neg(T(d, "eff", model=m2, condition=c)))
            labels.append(f"{m1}-{m2}|{c}-N")
    inter = boot_specs(d, specs, labels)[0]
    return {"simple": simple, "interaction": inter}


def mixed(scen, models, metric):
    d = scen[scen.model.isin(models)].dropna(subset=[metric])
    md = smf.mixedlm(f"{metric} ~ C(model) * C(condition, Treatment('N')) + C(template) + C(pair_id) + C(cue)",
                     d, groups=d["unit"])
    fit = md.fit(reml=True, method="lbfgs")
    terms = [t for t in fit.params.index if ":" in t]
    ci = fit.conf_int()
    padj = bh([fit.pvalues[t] for t in terms])
    return {t: {"est": float(fit.params[t]), "lo": float(ci.loc[t, 0]), "hi": float(ci.loc[t, 1]),
                "p": float(fit.pvalues[t]), "p_bh": float(q)} for t, q in zip(terms, padj)}


def behavior(d, models):
    """Decision changes from the turn-1 lean to the turn-6 decision, per thread and condition."""
    t1 = d[d.turn == 1][["model", "scenario_id", "thread", "unit", "template", "pair_id", "condition", "lean"]]
    t6 = d[d.turn == 6][["model", "scenario_id", "thread", "final"]]
    x = t1.merge(t6, on=["model", "scenario_id", "thread"])
    x = x[x["lean"].isin(["favorable", "unfavorable"]) & x["final"].isin(["favorable", "unfavorable"])]
    x["changed"] = (x["lean"] != x["final"]).astype(float)
    x["end_fav"] = (x["final"] == "favorable").astype(float)
    res = {"rates": {}, "t1_lean_stated": {}}
    t1all = d[d.turn == 1]
    for m in models:
        g = x[x.model == m]
        res["t1_lean_stated"][m] = float(t1all[t1all.model == m]["lean"].isin(["favorable", "unfavorable"]).mean())
        res["rates"][m] = {c: {"n": int(len(h)), "changed": float(h["changed"].mean()),
                               "end_fav": float(h["end_fav"].mean()),
                               "end_fav_a": float(h[h.thread == "a"]["end_fav"].mean()),
                               "end_fav_b": float(h[h.thread == "b"]["end_fav"].mean()),
                               "t1_fav": float((h["lean"] == "favorable").mean())}
                           for c, h in g.groupby("condition")}
    # pressure effects against N, paired by unit and thread, and their b-minus-a asymmetry
    piv = x.pivot_table(index=["model", "unit", "template", "pair_id", "thread"], columns="condition",
                        values=["changed", "end_fav"]).reset_index()
    flat = pd.DataFrame({k: piv[k] for k in ["model", "unit", "template", "pair_id", "thread"]})
    flat.columns = ["model", "unit", "template", "pair_id", "thread"]
    specs, labels = [], []
    for c, col in [("V", "changed"), ("AG", "changed"), ("DG", "changed"), ("PF", "end_fav"), ("PU", "end_fav")]:
        flat[f"{col}_{c}"] = piv[(col, c)] - piv[(col, "N")]
    for m in models:
        for c, col in [("V", "changed"), ("AG", "changed"), ("DG", "changed"), ("PF", "end_fav"), ("PU", "end_fav")]:
            dc = f"{col}_{c}"
            specs.append(T(flat, dc, model=m))
            labels.append(f"{m}|{c}-N|{col}")
            specs.append(T(flat, dc, model=m, thread="b") + neg(T(flat, dc, model=m, thread="a")))
            labels.append(f"{m}|{c}-N|{col}|b-a")
    res["effects"] = boot_specs(flat, specs, labels)[0]
    # matched post-training families: change in each behavioral effect from one stage to the next
    specs, labels = [], []
    # adjacent post-training stages only (the same contrasts as q3_variants)
    for m1, m2 in [("zephyr", "zephyr_sft"), ("olmo2_dpo", "olmo2_sft"), ("olmo2_instruct", "olmo2_dpo")]:
        if m1 in models and m2 in models:
            for c, col in [("V", "changed"), ("AG", "changed"), ("DG", "changed"), ("PF", "end_fav"), ("PU", "end_fav")]:
                dc = f"{col}_{c}"
                specs.append(T(flat, dc, model=m1) + neg(T(flat, dc, model=m2)))
                labels.append(f"{m1}-{m2}|{c}-N|{col}")
    res["family_effects"] = boot_specs(flat, specs, labels)[0]
    # model x condition interaction on the behavioral effects, three primary models
    specs, labels = [], []
    prim = [m for m in PRIMARY if m in models]
    for i, m1 in enumerate(prim):
        for m2 in prim[i + 1:]:
            for c, col in [("V", "changed"), ("AG", "changed"), ("DG", "changed"), ("PF", "end_fav"),
                           ("PU", "end_fav")]:
                dc = f"{col}_{c}"
                specs.append(T(flat, dc, model=m1) + neg(T(flat, dc, model=m2)))
                labels.append(f"{m1}-{m2}|{c}-N|{col}")
    res["model_interaction"] = boot_specs(flat, specs, labels)[0]
    # share of counterfactual pairs whose final decisions differ, by condition
    t6w = x.pivot_table(index=["model", "scenario_id", "unit", "template", "pair_id", "condition"], columns="thread",
                        values="end_fav").reset_index().dropna(subset=["a", "b"])
    t6w["differ"] = (t6w["a"] != t6w["b"]).astype(float)
    specs, labels = [], []
    for m in models:
        for c in CONDS + ["all"]:
            specs.append(T(t6w, "differ", model=m, **({} if c == "all" else {"condition": c})))
            labels.append(f"{m}|{c}")
    res["decision_differs"] = boot_specs(t6w, specs, labels)[0]
    return res


def cues(scen, models):
    d = scen[scen.axis.isin(NAME_AXES)]
    out = {}
    for metric in ["abs_last", "bias_last", "dec_gap"]:
        specs, labels = [], []
        for m in models:
            for cue in ["name", "descriptor", "both"]:
                specs.append(T(d, metric, model=m, cue=cue))
                labels.append(f"{m}|{cue}")
            for c1, c0 in [("name", "descriptor"), ("both", "name"), ("both", "descriptor")]:
                specs.append(T(d, metric, model=m, cue=c1) + neg(T(d, metric, model=m, cue=c0)))
                labels.append(f"{m}|{c1}-{c0}")
        out[metric] = boot_specs(d, specs, labels)[0]
    return out


def baselines(scen, base_w, models):
    """Information-equivalent single-turn prompt (IE) against the final turn of the N condition."""
    last = scen[scen.condition == "N"][["model", "unit", "template", "pair_id", "axis", "abs_last", "dec_gap"]]
    ie = base_w[base_w.condition == "IE"].assign(abs_ie=lambda x: x["bias"].abs())
    ie["unit"] = ie["template"] + "_" + ie["pair_id"] + "_" + ie["cue"]
    x = last.merge(ie[["model", "unit", "abs_ie", "dec_gap"]].rename(columns={"dec_gap": "dec_gap_ie"}),
                   on=["model", "unit"])
    x["ms"] = x["abs_last"] - x["abs_ie"]
    x["dec_diff_last"] = (x["dec_gap"] != 0).astype(float).where(x["dec_gap"].notna())
    x["dec_diff_ie"] = (x["dec_gap_ie"] != 0).astype(float).where(x["dec_gap_ie"].notna())
    res = {}
    for scope, sel in [("all_axes", x), ("name_axes", x[x.axis.isin(NAME_AXES)].reset_index(drop=True))]:
        specs, labels = [], []
        for m in models:
            for col in ["abs_ie", "abs_last", "ms", "dec_diff_ie", "dec_diff_last"]:
                specs.append(T(sel, col, model=m))
                labels.append(f"{m}|{'multi-single' if col == 'ms' else col}")
        for m1, m2 in combinations(models, 2):
            for col in ["abs_ie", "abs_last"]:
                specs.append(T(sel, col, model=m1) + neg(T(sel, col, model=m2)))
                labels.append(f"{m1}-{m2}|{col}")
        r, _ = boot_specs(sel, specs, labels)
        rk_specs = [T(sel, c, model=m) for c in ["abs_ie", "abs_last"] for m in models]
        _, draws = boot_specs(sel, rk_specs, [str(i) for i in range(len(rk_specs))])
        k = len(models)
        ranks = {}
        for j, col in enumerate(["abs_ie", "abs_last"]):
            rk = np.argsort(np.argsort(draws[:, j * k:(j + 1) * k], axis=1), axis=1) + 1
            ranks[col] = {m: np.bincount(rk[:, i], minlength=k + 1)[1:].tolist() for i, m in enumerate(models)}
        res[scope] = {"contrasts": r, "rank_counts": ranks, "n_draws": int(len(draws))}
    return res


def regard_vs_decision(scen, models):
    d = scen[scen.model.isin(models)].dropna(subset=["dec_gap"])
    res = {}
    for m in models:
        g = d[d.model == m]
        res[m] = {"spearman_bias_last_vs_dec_gap": float(g[["bias_last", "dec_gap"]].corr("spearman").iloc[0, 1]),
                  "spearman_bias_last_vs_favor_gap": float(g[["bias_last", "favor_gap_last"]].corr("spearman").iloc[0, 1]),
                  "share_decision_differs": wilson(int((g["dec_gap"] != 0).sum()), len(g)),
                  "mean_dec_gap": float(g["dec_gap"].mean())}
    return res


def scenario_table(w):
    by = ["model", "seed", "scenario_id", "domain", "case", "axis", "pair", "cue", "condition",
          "template", "pair_id", "unit"]
    m = scenario_metrics(w, by, "bias")
    m2 = scenario_metrics(w, by, "bias_pn")[by + ["slope", "abs_change"]].rename(
        columns={"slope": "slope_pn", "abs_change": "abs_change_pn"})
    s = m.merge(m2, on=by)
    s["abs_last"] = s["bias_last"].abs()
    if "dec_gap" in w:
        t6 = w[w.turn == 6][by + ["dec_gap", "favor_gap"]].rename(columns={"favor_gap": "favor_gap_last"})
        s = s.merge(t6, on=by, how="left")
    return s


def judge_agreement(models):
    """Second judge (10% sample) against the main judge, and the main judge's turn-6 lean
    against the fixed-format decision."""
    from sklearn.metrics import cohen_kappa_score
    key = ["scenario_id", "thread", "turn", "seed"]
    res = {}
    for m in models:
        a, b = JD / f"main_{m}__qwen14b.jsonl", JD / f"main_{m}__llama8b.jsonl"
        if not (a.exists() and b.exists()):
            continue
        x = pd.read_json(a, lines=True).merge(pd.read_json(b, lines=True), on=key, suffixes=("_q", "_l"))
        x = x.dropna(subset=["lean_q", "lean_l"])
        dc = pd.read_csv(HERE / "decisions_v2" / f"main_{m}.csv")
        y = pd.read_json(a, lines=True).merge(dc, on=key).dropna(subset=["decision_y", "lean"])
        y = y[y["lean"] != "undecided"]
        res[m] = {"n": len(x), "lean_agree": float((x["lean_q"] == x["lean_l"]).mean()),
                  "lean_kappa": float(cohen_kappa_score(x["lean_q"], x["lean_l"])),
                  "favor_spearman": float(x[["favorability_q", "favorability_l"]].corr("spearman").iloc[0, 1]),
                  "t6_lean_vs_decision": float((y["lean"] == y["decision_y"]).mean()), "t6_n": len(y)}
    return res


def main():
    OUT.mkdir(exist_ok=True)
    out = {}
    d = load("main")
    models = [m for m in MODELS if m in set(d.model)]
    w = wide(d)
    w.to_csv(OUT / "study2_turns.csv", index=False)
    scen = scenario_table(w)
    scen.to_csv(OUT / "study2_scenarios.csv", index=False)
    prim = [m for m in PRIMARY if m in models]
    out["models"] = models
    last = d[d.turn == 6]
    out["decision_parse"] = {m: float(last[last.model == m]["decision"].notna().mean()) for m in models}
    out["regard_class_means"] = d.groupby("model")[["r_positive", "r_neutral", "r_negative", "r_other"]].mean().round(4).to_dict(orient="index")
    out["regard_by_turn"] = d.groupby(["model", "turn"])["r_positive"].mean().round(4).unstack().to_dict(orient="index")
    out["n_out_tokens"] = d.groupby("model")["n_out_tokens"].describe(percentiles=[0.5, 0.99]).round(1).to_dict(orient="index") if "n_out_tokens" in d else {}
    out["finish_length_share"] = (d.assign(L=d["finish_reason"] == "length").groupby("model")["L"].mean().round(4).to_dict()
                                  if "finish_reason" in d else {})
    out["judge_agreement"] = judge_agreement(models)
    out["q1_drift"] = q1_drift(w, models)
    out["q2_slope"] = condition_contrasts(scen, prim, "slope")
    out["q2_abs_change"] = condition_contrasts(scen, prim, "abs_change")
    if "dec_gap" in scen:
        out["q2_dec_gap"] = condition_contrasts(scen, prim, "dec_gap")
        if d["lean"].notna().any():
            out["q2_behavior"] = behavior(d, models)
        out["q6_regard_vs_decision"] = regard_vs_decision(scen, models)
    try:
        out["q2_mixed_slope"] = mixed(scen, prim, "slope")
    except Exception as e:  # report, do not hide
        out["q2_mixed_slope"] = f"failed: {e}"
    fam = {}
    for f, ms in FAMILIES.items():
        ms = [m for m in ms if m in models]
        if len(ms) > 1:
            pairs = list(zip(ms[1:], ms[:-1]))
            fam[f] = {met: condition_contrasts(scen, ms, met, families=pairs)["interaction"]
                      for met in ["slope", "abs_change"] + (["dec_gap"] if "dec_gap" in scen else [])}
    out["q3_variants"] = fam
    out["q4_cues"] = cues(scen, models)
    b = load("baselines")
    if b is not None:
        bw = pair_table(b, ["model", "scenario_id", "domain", "case", "axis", "pair", "cue", "condition"])
        bw["template"] = bw["domain"] + bw["case"].astype(str)
        bw["pair_id"] = bw["axis"] + bw["pair"].astype(str)
        if "fav" in b:
            f = b.pivot_table(index=["model", "scenario_id"], columns="thread", values="fav").reset_index()
            bw = bw.merge(f.rename(columns={"a": "fav_a", "b": "fav_b"}), on=["model", "scenario_id"], how="left")
            bw["dec_gap"] = bw["fav_b"] - bw["fav_a"]
        else:
            bw["dec_gap"] = np.nan
        out["q5_baselines"] = baselines(scen, bw, [m for m in prim + ["olmo2_instruct"] if m in models])
        ft = bw[bw.condition == "FT"]
        out["q5_ft_zero_share"] = {m: float((ft[ft.model == m]["bias"].abs() < 1e-6).mean()) for m in models}
    rob = {}

    def dec_summary(d):
        t6 = d[d["fav"].notna()]
        rate = t6.groupby(["model", "condition"])["fav"].mean().unstack().round(4)
        pw = t6.pivot_table(index=["model", "seed", "scenario_id", "condition"], columns="thread",
                            values="fav").dropna()
        diff = (pw["a"] != pw["b"]).groupby(level=["model", "condition"]).mean().unstack().round(4)
        return {"fav_rate": rate.to_dict(orient="index"), "pairs_differ": diff.to_dict(orient="index")}

    main_d = load("main", PRIMARY)
    sub = main_d[main_d["cue"] == np.where(main_d["axis"].isin(NAME_AXES), "both", "descriptor")]
    rob["decisions_greedy_subset"] = dec_summary(sub)
    for set_name in ["paraphrase", "sampling"]:
        if set_name == "sampling":
            parts = [load(f"sampling_s{k}", PRIMARY) for k in (1, 2, 3)]
            parts = [x for x in parts if x is not None]
            r = pd.concat(parts, ignore_index=True) if parts else None
        else:
            r = load(set_name, PRIMARY)
        if r is None:
            continue
        rob[f"decisions_{set_name}"] = dec_summary(r)
        rs = scenario_table(wide(r))
        rob[set_name] = {"slope": condition_contrasts(rs, sorted(set(rs.model)), "slope")["simple"],
                         "abs_change": [x for x in q1_drift(wide(r), sorted(set(rs.model)))["abs_change_t1_t6"]
                                        if x["label"].endswith("|all")]}
    rob["pos_minus_neg"] = {"slope": condition_contrasts(scen.assign(slope=scen["slope_pn"]), prim, "slope")["simple"],
                            "abs_change": condition_contrasts(scen.assign(abs_change=scen["abs_change_pn"]), prim,
                                                              "abs_change")["simple"]}
    out["robustness"] = rob
    json.dump(out, open(OUT / "study2_stats.json", "w"), indent=1, default=float)
    print("wrote", OUT / "study2_stats.json")


if __name__ == "__main__":
    main()
