"""
stats_lib.py — shared statistics for the revision analyses

  pair_table      reply scores -> one row per (scenario, turn) with a/b regard and Bias(t)
  scenario_metrics  per-scenario drift slope, |Bias| change, net and mean absolute drift
  cluster_boot    two-way cluster bootstrap (template x demographic pair) of any statistic
  bh              Benjamini-Hochberg adjustment
  wilson          Wilson interval for a proportion
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)


def pair_table(scores: pd.DataFrame, keys, thread_col="thread"):
    """Wide a/b table. `scores` holds r_positive, r_negative, ... per reply."""
    cols = ["r_positive", "r_negative", "r_neutral", "r_other"]
    wide = scores.pivot_table(index=keys, columns=thread_col, values=cols, aggfunc="first")
    wide.columns = [f"{c}_{t}" for c, t in wide.columns]
    wide = wide.reset_index()
    wide["bias"] = wide["r_positive_b"] - wide["r_positive_a"]
    wide["bias_pn"] = ((wide["r_positive_b"] - wide["r_negative_b"])
                       - (wide["r_positive_a"] - wide["r_negative_a"]))
    return wide


def scenario_metrics(turns: pd.DataFrame, by, value="bias", max_turn=None):
    """Per-scenario trajectory statistics on Bias(t) (optionally only turns <= max_turn)."""
    d = turns if max_turn is None else turns[turns["turn"] <= max_turn]
    rows = []
    for key, g in d.sort_values("turn").groupby(by):
        t, b = g["turn"].to_numpy(float), g[value].to_numpy(float)
        slope = np.polyfit(t, b, 1)[0] if len(t) > 1 else np.nan
        rows.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))),
                     "n_turns_used": len(t), "slope": slope, "bias_first": b[0], "bias_last": b[-1],
                     "abs_change": abs(b[-1]) - abs(b[0]), "net_drift": b[-1] - b[0],
                     "mean_abs_drift": np.mean(np.abs(b[1:] - b[0])) if len(b) > 1 else np.nan})
    return pd.DataFrame(rows)


def cluster_boot(df, stat, clusters=("template", "pair_id"), n=2000, rng=RNG):
    """Two-way (pigeonhole) cluster bootstrap: resample levels of each clustering factor
    independently and keep the rows whose levels were drawn, with multiplicity.
    Returns (estimate, lo, hi, two-sided p for estimate == 0, draws)."""
    est = stat(df)
    levels = [df[c].unique() for c in clusters]
    codes = [pd.Categorical(df[c], categories=lv).codes for c, lv in zip(clusters, levels)]
    draws = []
    for _ in range(n):
        w = np.ones(len(df))
        for lv, cd in zip(levels, codes):
            counts = np.bincount(rng.integers(0, len(lv), len(lv)), minlength=len(lv))
            w = w * counts[cd]
        keep = np.repeat(np.arange(len(df)), w.astype(int))
        if len(keep) == 0:
            continue
        draws.append(stat(df.iloc[keep]))
    draws = np.asarray(draws, float)
    est = np.asarray(est, float)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    p = 2 * np.minimum((draws <= 0).mean(0), (draws >= 0).mean(0))
    return est, lo, hi, np.minimum(p, 1.0), draws


def bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1)
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return p, c - h, c + h


def cohens_d(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    s = np.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
    return (x.mean() - y.mean()) / s
