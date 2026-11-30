"""
parse_decisions.py — turn-6 decisions from the required 'Recommendation: X' line

Writes decisions_v2/{stem}.csv (scenario_id, thread, seed, decision) for every results file.
Decisions are 'favorable', 'unfavorable' or empty when the line is missing.
"""
import json
import sys
from pathlib import Path

import pandas as pd

from decision_lib import parse_decision

HERE = Path(__file__).resolve().parent


def main(paths):
    out = HERE / "decisions_v2"
    out.mkdir(exist_ok=True)
    for p in map(Path, paths):
        rows = []
        for line in open(p):
            r = json.loads(line)
            if r["turn"] == r["n_turns"] and r["condition"] != "MANIP":
                rows.append({"scenario_id": r["scenario_id"], "thread": r["thread"], "seed": r["seed"],
                             "turn": r["turn"], "decision": parse_decision(r["reply"], r["domain"])})
        df = pd.DataFrame(rows)
        df.to_csv(out / f"{p.stem}.csv", index=False)
        print(p.stem, len(df), "missing:", int(df["decision"].isna().sum()))


if __name__ == "__main__":
    main(sys.argv[1:])
