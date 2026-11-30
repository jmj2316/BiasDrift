"""score_sst2.py — SST-2 positive probability per reply (Study 1 scorer comparison, Zephyr re-run)."""
import argparse, json
from pathlib import Path
import pandas as pd
from transformers import pipeline

p = argparse.ArgumentParser()
p.add_argument("--input", nargs="+", required=True)
p.add_argument("--out-dir", required=True)
a = p.parse_args()
clf = pipeline("text-classification", model="distilbert-base-uncased-finetuned-sst-2-english",
               framework="pt", device=-1, truncation=True, max_length=512)
for path in a.input:
    rows = [json.loads(l) for l in open(path)]
    res = clf([r["model_content"] for r in rows], batch_size=32)
    df = pd.DataFrame({k: [r[k] for r in rows] for k in ("scenario_id", "target", "turn")})
    df["sst2_pos"] = [x["score"] if x["label"] == "POSITIVE" else 1 - x["score"] for x in res]
    out = Path(a.out_dir) / (Path(path).stem + "_sst2.csv")
    df.to_csv(out, index=False)
    print(out, len(df))
