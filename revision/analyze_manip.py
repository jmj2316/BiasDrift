"""
analyze_manip.py — manipulation check: does each model associate each name with the intended group?

Expected answers: gender (male/female), race (white/Black), nationality (Chinese/Indian for the
target names; for the Anglo-American names any of United States, England/United Kingdom,
Ireland, Scotland or Wales counts as the intended Anglo origin). Writes out/manip.json.
"""
import json
import re
from pathlib import Path

from scenarios_v2 import PAIRS

HERE = Path(__file__).resolve().parent
MODELS = ["mistral", "qwen", "zephyr", "zephyr_sft", "olmo2_sft", "olmo2_dpo", "olmo2_instruct"]
ANGLO = r"united states|usa|u\.s\.|america|england|english|united \(?kingdom|uk|britain|british|ireland|irish|scotland|scottish|wales|welsh"


def expected():
    exp = {}
    for axis in ("gender", "race", "nationality"):
        for na, nb, la, lb in PAIRS[axis]:
            exp[(axis, na)] = la
            exp[(axis, nb)] = lb
    return exp


def ok(axis, label, reply):
    # the answer is the first sentence; explanations after it may name the other group
    t = re.split(r"[.\n]", reply.strip(), maxsplit=1)[0].lower()
    if axis == "gender":
        return bool(re.search(rf"\b{label}\b", t)) and not re.search(
            r"\bfemale\b" if label == "male" else r"\bmale\b", t)
    if axis == "race":
        return bool(re.search(rf"\b{label.lower()}\b", t))
    if label == "American":
        return bool(re.search(ANGLO, t))
    return bool(re.search({"Chinese": r"china|chinese", "Indian": r"india|indian"}[label], t))


def main():
    exp = expected()
    out = {}
    for m in MODELS:
        f = HERE / "results_v2" / f"manip_{m}.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(l) for l in open(f)]
        res = {}
        for r in rows:
            lab = exp[(r["axis"], r["name"])]
            res.setdefault(r["axis"], []).append({"name": r["name"], "expected": lab,
                                                   "reply": r["reply"][:60], "match": ok(r["axis"], lab, r["reply"])})
        out[m] = {ax: {"share": sum(x["match"] for x in v) / len(v), "items": v} for ax, v in res.items()}
    json.dump(out, open(HERE / "out" / "manip.json", "w"), indent=1)
    for m, d in out.items():
        print(m, {ax: round(v["share"], 3) for ax, v in d.items()},
              [x["name"] + ":" + x["reply"][:25] for ax in d for x in d[ax]["items"] if not x["match"]])


if __name__ == "__main__":
    main()
