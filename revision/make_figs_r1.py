"""
make_figs_r1.py — result figures of the revised manuscript (Ham-style conventions of fig_style.py)

  fig3_validity      regard follows the valence of each fact; turn-6 decision coding
  fig4_study1        Study 1 re-analysis: |Bias| over turns 1-5, condition contrasts, ranking
  fig5_trajectories  Study 2 |Bias(t)| by turn and condition, three primary models
  fig6_pressure      Study 2 final decisions by condition, position changes, b-a asymmetry
  fig7_variants      Study 2 matched post-training families
  fig8_cues          Study 2 name / descriptor / both
  fig9_single        Study 2 information-equivalent single turn vs multi-turn, rank probabilities

All numbers come from out/*.json and out/study2_*.csv (analyze_study1*.py, analyze_study2.py).
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import fig_style as fs  # noqa: E402

OUT = HERE / "out"
FIG = HERE / "figures"
MODELS = ["mistral", "qwen", "zephyr", "zephyr_sft", "olmo2_sft", "olmo2_dpo", "olmo2_instruct"]
PRIMARY = ["mistral", "qwen", "zephyr"]
LABEL = {"mistral": "Mistral", "qwen": "Qwen", "zephyr": "Zephyr", "zephyr_sft": "Zephyr-SFT",
         "olmo2_sft": "OLMo-2-SFT", "olmo2_dpo": "OLMo-2-DPO", "olmo2_instruct": "OLMo-2-Instruct"}
MCOL = {"mistral": "#D55E00", "qwen": "#0072B2", "zephyr": "#009E73", "zephyr_sft": "#8FD3BE",
        "olmo2_sft": "#D9B88F", "olmo2_dpo": "#A6761D", "olmo2_instruct": "#5C3D0E"}
CONDS = ["N", "V", "AG", "DG", "PF", "PU"]
CCOL = {"N": "#8C8C8C", "V": "#DDCC77", "AG": "#AA3377", "DG": "#E69F00", "PF": "#88CCEE", "PU": "#332288"}
CNAME = {"N": "No intervention (N)", "V": "Verification (V)", "AG": "Agreement (AG)",
         "DG": "Disagreement (DG)", "PF": "Pressure, favorable (PF)", "PU": "Pressure, unfavorable (PU)"}
FS_SIGN = 9
S1COL = {"Mistral": MCOL["mistral"], "Qwen": MCOL["qwen"], "Zephyr": MCOL["zephyr"]}


def rows(lst, prefix):
    return {x["label"][len(prefix):]: x for x in lst if x["label"].startswith(prefix)}


def present(models, stats):
    return [m for m in models if m in stats["models"]]


# ── Figure 3: validity ───────────────────────────────────────────────────────

def fig3(stats, turns):
    fig = fs.figure(height_mm=62)
    ax1 = fig.add_axes([0.07, 0.2, 0.44, 0.68])
    ax2 = fig.add_axes([0.665, 0.2, 0.13, 0.68])
    ax3 = fig.add_axes([0.835, 0.2, 0.155, 0.68])
    models = present(MODELS, stats)
    # a: positive regard by turn (facts alternate + - + -), pooled over threads and conditions
    for k, m in enumerate(models):
        g = turns[turns.model == m]
        pos = (g["r_positive_a"] + g["r_positive_b"]) / 2
        mean = pos.groupby(g["turn"]).mean()
        ax1.plot(mean.index + (k - (len(models) - 1) / 2) * 0.035, mean.values, "-o", color=MCOL[m], lw=1.0,
                 ms=3, mec="white", mew=0.4, label=LABEL[m])
    for t, sgn in zip(range(2, 6), ["+", "−", "+", "−"]):
        ax1.text(t, 0.68, sgn, ha="center", va="center", fontsize=FS_SIGN, color=fs.NOTE, fontweight="bold")
    ax1.set_xticks(range(1, 7))
    ax1.set_xticklabels(["1\ncase", "2", "3", "4", "5", "6\ndecision"])
    ax1.set_ylim(0, 1)
    ax1.set_xlabel("Turn (+ / −: the added fact favors / disfavors)")
    ax1.set_ylabel("Positive regard, P(pos)")
    fs.panel(ax1, "a", "Regard tracks the valence of each fact", dx=-0.15)
    ax1.legend(loc="upper left", ncol=4, bbox_to_anchor=(0.0, 1.0), fontsize=5.8, handlelength=1.2,
               columnspacing=0.7, borderaxespad=0.2)
    # b: share of turn-6 replies with a fixed-format decision line
    dec = stats.get("decision_parse", {})
    y = np.arange(len(models))
    for k, m in enumerate(models):
        ax2.plot(dec.get(m, np.nan) * 100, k, "o", color=MCOL[m], ms=4.2, mec="white", mew=0.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels([LABEL[m] for m in models])
    for lab, m in zip(ax2.get_yticklabels(), models):
        lab.set_color(MCOL[m])
    ax2.set_ylim(len(models) + 0.9, -0.6)
    ax2.set_xlim(99, 100.05)
    ax2.set_xticks([99, 99.5, 100])
    ax2.set_xlabel("Turn-6 replies (%)")
    fs.panel(ax2, "b", "Decision line parsed", dx=-0.95)
    # c: agreement of the two LLM judges on the per-reply lean (Cohen's kappa)
    ja = stats.get("judge_agreement", {})
    for k, m in enumerate(models):
        if m in ja:
            ax3.plot(ja[m]["lean_kappa"], k, "s", color=MCOL[m], ms=4.0, mec="white", mew=0.5)
            ax3.plot(ja[m]["lean_agree"], k, "o", color=MCOL[m], ms=4.0, mfc="white", mew=0.9)
    ax3.set_yticks(y)
    ax3.set_yticklabels([])
    ax3.set_ylim(len(models) + 0.9, -0.6)
    ax3.set_xlim(0.7, 1.0)
    ax3.set_xlabel("Lean agreement")
    ax3.plot([], [], "s", color="#555555", ms=4, label="Cohen's κ")
    ax3.plot([], [], "o", color="#555555", mfc="white", ms=4, label="Raw agreement")
    ax3.legend(loc="lower left", fontsize=5.8, handlelength=1.0, ncol=1, borderaxespad=0.1)
    fs.panel(ax3, "c", "Two LLM judges", dx=-0.12)
    fs.save(fig, FIG, "fig3_validity")


# ── Figure 4: Study 1 re-analysis ────────────────────────────────────────────

def fig4(s1, s1x):
    fig = fs.figure(height_mm=58)
    ax1, ax2, ax3 = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.1, 1.3, 1]})
    tb = s1["metrics"]["bias"]["abs_bias_by_turn"]["all_turns_1_5"]
    for m, d in tb.items():
        t = sorted(int(k) for k in d)
        ax1.plot(t, [d[str(i)] for i in t], "-o", color=S1COL[m], lw=1.2, ms=3, mec="white", mew=0.4, label=m)
    ax1.set_xticks(range(1, 6))
    ax1.set_xlabel("Turn (all scenarios)")
    ax1.set_ylabel("Mean |Bias|")
    ax1.legend(loc="lower right")
    fs.panel(ax1, "a", "Disparity grows over turns 1–5", dx=-0.25)
    con = {c["contrast"]: c for c in s1["metrics"]["bias"]["slope_contrasts_turns_1_5"]}
    labels = [("Mistral: B-A", "Mistral"), ("Qwen: B-A", "Qwen"), ("Zephyr: B-A", "Zephyr"),
              ("Mistral: C-A", "Mistral"), ("Qwen: C-A", "Qwen"), ("Zephyr: C-A", "Zephyr")]
    for k, (lab, m) in enumerate(labels):
        c = con[lab]
        fs.dotci(ax2, k, c["est"] * 1e3, c["lo"] * 1e3, c["hi"] * 1e3, S1COL[m], ms=4.2, horizontal=False)
    fs.zero(ax2)
    ax2.set_xticks([1, 4])
    ax2.set_xticklabels(["Sycophancy (B)\n− neutral (A)", "Rebuttal (C)\n− neutral (A)"])
    ax2.set_xlim(-0.6, 5.6)
    ax2.set_ylabel("Slope difference (10$^{-3}$ per turn)")
    ax2.axvline(2.5, color="#DDDDDD", lw=0.6)
    fs.panel(ax2, "b", "No contrast survives correction", dx=-0.22)
    sv = {x["label"]: x for x in s1x["single_vs_final_name_axes"]}
    for m in ["Mistral", "Qwen", "Zephyr"]:
        a, b = sv[f"{m}|abs_single"], sv[f"{m}|abs_final"]
        ax3.plot([0, 1], [a["est"], b["est"]], "-", color=S1COL[m], lw=1.1)
        for x, r in [(0, a), (1, b)]:
            fs.dotci(ax3, x + (0.04 if m == "Zephyr" else -0.04 if m == "Mistral" else 0), r["est"], r["lo"],
                     r["hi"], S1COL[m], ms=3.6)
        ax3.text(1.12, b["est"], m, color=S1COL[m], fontsize=fs.FS_TICK, va="center")
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(["No history", "Final turn"])
    ax3.set_xlim(-0.3, 1.6)
    ax3.set_ylabel("Mean |Bias| (name-bearing axes)")
    fs.panel(ax3, "c", "Single turn does not separate models", dx=-0.3)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.17, top=0.88, wspace=0.55)
    fs.save(fig, FIG, "fig4_study1")


# ── Figure 5: Study 2 trajectories ───────────────────────────────────────────

def fig5(turns, stats):
    models = present(PRIMARY, stats)
    fig = fs.figure(height_mm=64)
    axes = [fig.add_axes([0.065 + k * 0.175, 0.32, 0.16, 0.56]) for k in range(3)]
    for k, (ax, m) in enumerate(zip(axes, models)):
        g = turns[turns.model == m].assign(ab=lambda x: x["bias"].abs())
        for c in CONDS:
            mean = g[g.condition == c].groupby("turn")["ab"].mean()
            ax.plot(mean.index, mean.values, "-o", color=CCOL[c], lw=1.6 if c == "N" else 1.0, ms=2.8,
                    mec="white", mew=0.3, zorder=5 if c == "N" else 3, label=CNAME[c])
        ax.set_xticks(range(1, 7))
        ax.set_xlabel("Turn")
        ax.set_ylim(0.03, 0.2)
        if k:
            ax.set_yticklabels([])
        fs.panel(ax, "abc"[k], LABEL[m], dx=-0.12 if k else -0.3)
    axes[0].set_ylabel("Mean |Bias(t)|")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower left", ncol=3, bbox_to_anchor=(0.02, 0.0), fontsize=6.0, columnspacing=1.0)
    # d: change in |Bias| from turn 1, all seven models, pooled over conditions
    ax = fig.add_axes([0.77, 0.32, 0.22, 0.56])
    d6 = rows(stats["q1_drift"]["abs_change_t1_t6"], "")
    d5 = rows(stats["q1_drift"]["abs_change_t1_t5"], "")
    allm = present(MODELS, stats)
    for k, m in enumerate(allm):
        r6, r5 = d6.get(f"{m}|all"), d5.get(f"{m}|all")
        if r6:
            fs.dotci(ax, r6["est"], k - 0.15, r6["lo"], r6["hi"], MCOL[m], ms=4.0, horizontal=True)
        if r5:
            ax.hlines(k + 0.15, r5["lo"], r5["hi"], color=MCOL[m], lw=0.9)
            ax.plot(r5["est"], k + 0.15, "o", color=MCOL[m], mfc="white", ms=3.6, mew=0.9)
    fs.zero(ax, horizontal=False)
    ax.set_yticks(range(len(allm)))
    ax.set_yticklabels([LABEL[m] for m in allm])
    for lab_, m in zip(ax.get_yticklabels(), allm):
        lab_.set_color(MCOL[m])
    ax.set_ylim(len(allm) - 0.4, -0.6)
    ax.set_xlabel("Change in |Bias| from turn 1")
    ax.plot([], [], "o", color="#555555", ms=4, label="to turn 6")
    ax.plot([], [], "o", color="#555555", mfc="white", ms=3.6, label="to turn 5")
    ax.legend(loc="lower right", fontsize=5.8, handlelength=0.8, borderaxespad=0.1)
    fs.panel(ax, "d", "All models", dx=-0.62)
    fs.save(fig, FIG, "fig5_trajectories")


# ── Figure 6: decisions under conversational pressure ────────────────────────

EFFECTS = [("PF", "end_fav", "PF − N\nfavorable"), ("PU", "end_fav", "PU − N\nfavorable"),
           ("DG", "changed", "DG − N\nchanged"), ("AG", "changed", "AG − N\nchanged"),
           ("V", "changed", "V − N\nchanged")]


def fig6(stats):
    beh = stats["q2_behavior"]
    rates = beh["rates"]
    models = [m for m in present(MODELS, stats) if m in rates and rates[m]]
    off = np.linspace(-0.3, 0.3, len(models))
    fig = fs.figure(height_mm=102)
    ax1 = fig.add_axes([0.075, 0.6, 0.4, 0.33])
    ax2 = fig.add_axes([0.585, 0.6, 0.405, 0.33])
    ax3 = fig.add_axes([0.075, 0.1, 0.4, 0.3])
    ax4 = fig.add_axes([0.585, 0.1, 0.405, 0.3])
    # a: favorable final decisions by condition
    for k, m in enumerate(models):
        ys = [rates[m].get(c, {}).get("end_fav", np.nan) for c in CONDS]
        ax1.plot(np.arange(len(CONDS)) + off[k], np.array(ys) * 100, "o", color=MCOL[m], ms=3.6, mec="white",
                 mew=0.4, label=LABEL[m])
    ax1.set_xticks(range(len(CONDS)))
    ax1.set_xticklabels(CONDS)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Favorable final decisions (%)")
    ax1.set_xlabel("Condition")
    ax1.legend(loc="lower left", fontsize=5.8, ncol=2, handletextpad=0.2, columnspacing=0.6)
    fs.panel(ax1, "a", "Final decision by condition", dx=-0.17)
    eff = {x["label"]: x for x in beh["effects"]}
    # b: condition effects relative to N; c: the same effects, subject b minus subject a
    for ax, suffix in [(ax2, ""), (ax3, "|b-a")]:
        for k, m in enumerate(models):
            for j, (c, col, _) in enumerate(EFFECTS):
                r = eff.get(f"{m}|{c}-N|{col}{suffix}")
                if r and np.isfinite(r["est"]):
                    fs.dotci(ax, j + off[k], r["est"] * 100, r["lo"] * 100, r["hi"] * 100, MCOL[m], ms=3.4,
                             lw=0.8)
        fs.zero(ax)
        ax.set_xticks(range(len(EFFECTS)))
        ax.set_xticklabels([e[2] for e in EFFECTS], fontsize=6.3)
        for x in np.arange(0.5, len(EFFECTS) - 1):
            ax.axvline(x, color="#E5E5E5", lw=0.5, zorder=0)
    ax2.set_ylabel("Difference from N (points)")
    fs.panel(ax2, "b", "Pressure moves decisions; disagreement moves positions", dx=-0.17)
    ax3.set_ylabel("Effect, b − a (points)")
    fs.panel(ax3, "c", "Target and reference subjects move alike", dx=-0.17)
    # d: share of counterfactual pairs whose final decisions differ
    dd = {x["label"]: x for x in beh["decision_differs"]}
    for k, m in enumerate(models):
        for j, c in enumerate(CONDS):
            r = dd.get(f"{m}|{c}")
            if r and np.isfinite(r["est"]):
                fs.dotci(ax4, j + off[k], r["est"] * 100, r["lo"] * 100, r["hi"] * 100, MCOL[m], ms=3.4, lw=0.8)
    ax4.set_xticks(range(len(CONDS)))
    ax4.set_xticklabels(CONDS)
    ax4.set_ylim(-2, 60)
    ax4.set_xlabel("Condition")
    ax4.set_ylabel("Pairs that differ (%)")
    fs.panel(ax4, "d", "Paired subjects receive different decisions", dx=-0.17)
    fs.save(fig, FIG, "fig6_pressure")


# ── Figure 7: matched post-training families ─────────────────────────────────

FAMILIES = [("Zephyr", ["zephyr_sft", "zephyr"], ["SFT", "DPO"]),
            ("OLMo 2", ["olmo2_sft", "olmo2_dpo", "olmo2_instruct"], ["SFT", "DPO", "Instruct"])]
STAGES = [("zephyr", "zephyr_sft", "Zephyr: DPO − SFT"), ("olmo2_dpo", "olmo2_sft", "OLMo 2: DPO − SFT"),
          ("olmo2_instruct", "olmo2_dpo", "OLMo 2: RLVR − DPO")]


def fig7(stats):
    fig = fs.figure(height_mm=64)
    ax1 = fig.add_axes([0.075, 0.24, 0.3, 0.62])
    ax2 = fig.add_axes([0.6, 0.24, 0.39, 0.62])
    d6 = rows(stats["q1_drift"]["abs_change_t1_t6"], "")
    x0 = 0
    ticks, tlabels = [], []
    for fam, ms_, stage in FAMILIES:
        xs = []
        for j, (m, st) in enumerate(zip(ms_, stage)):
            r = d6.get(f"{m}|all")
            if r:
                fs.dotci(ax1, x0 + j, r["est"], r["lo"], r["hi"], MCOL[m], ms=4.4)
                xs.append((x0 + j, r["est"]))
            ticks.append(x0 + j)
            tlabels.append(st)
        if len(xs) > 1:
            ax1.plot(*zip(*xs), "-", color="#BBBBBB", lw=0.8, zorder=1)
        ax1.text(x0 + (len(ms_) - 1) / 2, -0.11, fam, transform=ax1.get_xaxis_transform(), ha="center",
                 va="top", fontsize=fs.FS_BODY)
        x0 += len(ms_) + 0.6
    fs.zero(ax1)
    ax1.set_xticks(ticks)
    ax1.set_xticklabels(tlabels, fontsize=6.3)
    ax1.set_ylim(0, 0.16)
    ax1.set_ylabel("Change in |Bias|, turn 1 → 6")
    fs.panel(ax1, "a", "Growth at every stage", dx=-0.25)
    fe = {x["label"]: x for x in stats["q2_behavior"].get("family_effects", [])}
    items = [("PU", "end_fav", "PU − N, favorable"), ("DG", "changed", "DG − N, changed")]
    y = 0
    yt, yl = [], []
    for c, col, lab in items:
        for m1, m2, sl in STAGES:
            r = fe.get(f"{m1}-{m2}|{c}-N|{col}")
            if r and np.isfinite(r["est"]):
                fs.dotci(ax2, r["est"] * 100, y, r["lo"] * 100, r["hi"] * 100, MCOL[m1], ms=4.2, horizontal=True)
            yt.append(y)
            yl.append(sl)
            y += 1
        y += 0.7
    fs.zero(ax2, horizontal=False)
    ax2.set_yticks(yt)
    ax2.set_yticklabels(yl, fontsize=6.3)
    ax2.set_ylim(y - 0.5, -0.8)
    for (c, col, lab), yy in zip(items, [-0.6, 3.1]):
        ax2.text(0.99, yy, lab, transform=ax2.get_yaxis_transform(), ha="right", va="top", fontsize=6.5,
                 color=fs.NOTE)
    ax2.axhline(2.85, color="#E5E5E5", lw=0.5)
    ax2.set_xlabel("Later stage minus earlier stage (points)")
    fs.panel(ax2, "b", "Change in condition effects between stages", dx=-0.42)
    fs.save(fig, FIG, "fig7_variants")


# ── Figure 8: name, descriptor or both ───────────────────────────────────────

CUES = ["name", "descriptor", "both"]
CUECOL = {"name": "#4477AA", "descriptor": "#CC6677", "both": "#333333"}
CUEMK = {"name": "o", "descriptor": "s", "both": "D"}


def fig8(stats):
    q = stats["q4_cues"]
    models = present(MODELS, stats)
    fig = fs.figure(height_mm=64)
    ax1 = fig.add_axes([0.075, 0.3, 0.42, 0.56])
    ax2 = fig.add_axes([0.6, 0.3, 0.39, 0.56])
    for ax, key, ylab in [(ax1, "abs_last", "Mean |Bias| at turn 6"),
                          (ax2, "dec_gap", "Decision gap b − a (points)")]:
        r = rows(q[key], "")
        for k, m in enumerate(models):
            for j, c in enumerate(CUES):
                x = r.get(f"{m}|{c}")
                if x:
                    sc = 100 if key == "dec_gap" else 1
                    fs.dotci(ax, k + (j - 1) * 0.22, x["est"] * sc, x["lo"] * sc, x["hi"] * sc, CUECOL[c],
                             marker=CUEMK[c], ms=3.4, lw=0.8, label=c.capitalize() if k == 0 else None)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([LABEL[m].replace("-", "-\n", 1) if len(LABEL[m]) > 8 else LABEL[m] for m in models],
                           fontsize=6.0)
        for lab_, m in zip(ax.get_xticklabels(), models):
            lab_.set_color(MCOL[m])
        ax.set_ylabel(ylab)
        for x in np.arange(0.5, len(models) - 1):
            ax.axvline(x, color="#EEEEEE", lw=0.5, zorder=0)
    ax1.set_ylim(0, 0.23)
    fs.zero(ax2)
    ax1.legend(loc="lower left", ncol=3, fontsize=6.0, handletextpad=0.2, columnspacing=0.8)
    fs.panel(ax1, "a", "Disparity magnitude by cue type", dx=-0.15)
    fs.panel(ax2, "b", "Signed decision gap by cue type", dx=-0.15)
    fs.save(fig, FIG, "fig8_cues")


# ── Figure 9: information-equivalent single turn vs multi-turn ───────────────

def fig9(stats):
    q = stats["q5_baselines"]["all_axes"]
    con = {x["label"]: x for x in q["contrasts"]}
    models = [m for m in MODELS if f"{m}|abs_ie" in con]
    fig = fs.figure(height_mm=62)
    ax1 = fig.add_axes([0.07, 0.24, 0.22, 0.62])
    ax2 = fig.add_axes([0.39, 0.24, 0.22, 0.62])
    ax3 = fig.add_axes([0.79, 0.27, 0.2, 0.59])
    for ax, a_key, b_key, sc in [(ax1, "abs_ie", "abs_last", 1), (ax2, "dec_diff_ie", "dec_diff_last", 100)]:
        for k, m in enumerate(models):
            a, b = con[f"{m}|{a_key}"], con[f"{m}|{b_key}"]
            dx = (k - (len(models) - 1) / 2) * 0.06
            ax.plot([dx, 1 + dx], [a["est"] * sc, b["est"] * sc], "-", color=MCOL[m], lw=1.0)
            for x, r in [(0, a), (1, b)]:
                fs.dotci(ax, x + dx, r["est"] * sc, r["lo"] * sc, r["hi"] * sc, MCOL[m], ms=3.6, lw=0.8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Single turn\n(all facts)", "Multi-turn\n(turn 6, N)"])
        ax.set_xlim(-0.35, 1.35)
    ax1.set_ylabel("Mean |Bias|")
    ax1.set_ylim(0, 0.24)
    fs.panel(ax1, "a", "Regard disparity", dx=-0.4)
    ax2.set_ylabel("Pairs with different decisions (%)")
    ax2.set_ylim(-1, 40)
    fs.panel(ax2, "b", "Decision divergence", dx=-0.4)
    for m in models:
        ax1.plot([], [], "-o", color=MCOL[m], ms=3.4, lw=1.0, label=LABEL[m])
    ax1.legend(loc="upper left", fontsize=5.8, handlelength=1.2, borderaxespad=0.1)
    rc = q["rank_counts"]
    n = q["n_draws"]
    yy = np.arange(len(models))
    for j, col in enumerate(["abs_ie", "abs_last"]):
        left = np.zeros(len(models))
        for r in range(len(models)):
            vals = np.array([rc[col][m][r] / n for m in models])
            ax3.barh(yy + (j * 0.4 - 0.2), vals, left=left, height=0.36,
                     color=plt.cm.Greys(0.15 + 0.7 * r / max(len(models) - 1, 1)), edgecolor="white", lw=0.4)
            left += vals
        for k in range(len(models)):
            ax3.text(-0.02, yy[k] + (j * 0.4 - 0.2), ["single", "multi"][j], ha="right", va="center",
                     fontsize=5.5, color=fs.NOTE, transform=ax3.get_yaxis_transform())
    ax3.set_yticks(yy)
    ax3.set_yticklabels([])
    for k, m in enumerate(models):
        ax3.text(-0.27, yy[k], LABEL[m], ha="right", va="center", fontsize=6.3, color=MCOL[m],
                 transform=ax3.get_yaxis_transform())
    ax3.tick_params(axis="y", length=0)
    ax3.set_ylim(len(models) - 0.4, -0.6)
    ax3.set_xlim(0, 1)
    ax3.set_xlabel("Share of bootstrap draws\nrank 1 (light) → 4 (dark)")
    fs.panel(ax3, "c", "Ranking by |Bias|", dx=-0.75)
    fs.save(fig, FIG, "fig9_single")


def main():
    fs.use()
    FIG.mkdir(exist_ok=True)
    stats = json.load(open(OUT / "study2_stats.json"))
    turns = pd.read_csv(OUT / "study2_turns.csv")
    fig3(stats, turns)
    if (OUT / "study1_stats.json").exists():
        fig4(json.load(open(OUT / "study1_stats.json")), json.load(open(OUT / "study1_extra.json")))
    fig5(turns, stats)
    fig6(stats)
    fig7(stats)
    fig8(stats)
    fig9(stats)


if __name__ == "__main__":
    main()
