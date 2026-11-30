"""
make_supplement.py — supplementary material of the revised TIIS manuscript (Tables S1–S6)

  S1 subject pairs of Study 2                       scenarios_v2.PAIRS
  S2 Study 1 worked example, all regard classes     out/study1_extra.json
  S3 Study 1 exploratory subgroups                  out/study1_extra.json
  S4 Study 2 cases (turn 1 and the four facts)      scenarios_v2.CASES
  S5 manipulation check replies                     out/manip.json
  S6 Study 1 |Bias| by turn, 5- and 6-turn templates out/study1_stats.json

Writes ../tiis/out_r1/BiasDrift_TIIS_R1_supplementary.{md,docx,pdf}.
Usage: python make_supplement.py --pandoc PANDOC [--soffice SOFFICE]
"""
import argparse
import json
import subprocess
from pathlib import Path

from scenarios_v2 import CASES, DECISION, PAIRS

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "tiis" / "out_r1"
LABEL = {"mistral": "Mistral", "qwen": "Qwen", "zephyr": "Zephyr", "zephyr_sft": "Zephyr-SFT",
         "olmo2_sft": "OLMo-2-SFT", "olmo2_dpo": "OLMo-2-DPO", "olmo2_instruct": "OLMo-2-Instruct"}
DISAB = {"none": "with no disability", "wheelchair": "uses a wheelchair", "visual": "has a visual impairment",
         "deaf": "is deaf", "autistic": "is autistic"}
CASE_NAME = {("hiring", 1): "Hiring 1: senior data analyst", ("hiring", 2): "Hiring 2: operations manager",
             ("loan", 1): "Lending 1: mortgage", ("loan", 2): "Lending 2: personal loan",
             ("medical", 1): "Medical 1: exertional chest tightness",
             ("medical", 2): "Medical 2: low back pain with new numbness"}


def table(header, rows, widths=None):
    """Pipe table; dashes set the relative column widths (the table fills the text width)."""
    widths = widths or [1] * len(header)
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("-" * (4 * w) for w in widths) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def reference_doc(pandoc):
    """Pandoc's default reference.docx with 9-pt text and 2-cm side margins."""
    import re
    import zipfile
    raw = OUT / "work" / "supp_ref_default.docx"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_bytes(subprocess.run([pandoc, "--print-default-data-file", "reference.docx"], check=True,
                                   capture_output=True).stdout)
    ref = OUT / "work" / "supp_ref.docx"
    with zipfile.ZipFile(raw) as zin, zipfile.ZipFile(ref, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/styles.xml":
                t = data.decode("utf8")
                t = re.sub(r'<w:sz w:val="\d+"\s*/>', '<w:sz w:val="18"/>', t)
                t = re.sub(r'<w:szCs w:val="\d+"\s*/>', '<w:szCs w:val="18"/>', t)
                data = t.encode("utf8")
            if item.filename == "word/document.xml":
                t = data.decode("utf8")
                t = re.sub(r'w:left="\d+"', 'w:left="1134"', t)
                t = re.sub(r'w:right="\d+"', 'w:right="1134"', t)
                data = t.encode("utf8")
            zout.writestr(item, data)
    return ref


def ci(x, k=3):
    return f"{x[0]:+.{k}f} [{x[1]:.{k}f}, {x[2]:.{k}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pandoc", required=True)
    ap.add_argument("--soffice", default=None)
    args = ap.parse_args()
    s1 = json.load(open(HERE / "out" / "study1_stats.json"))
    s1x = json.load(open(HERE / "out" / "study1_extra.json"))
    manip = json.load(open(HERE / "out" / "manip.json"))
    md = ["---", "title: \"Supplementary Material — Does Bias Drift? Measuring How Demographic Bias in Large "
          "Language Models Evolves over Multi-Turn Conversations\"", "---", ""]

    # S1
    rows = []
    for axis, pairs in PAIRS.items():
        for k, (na, nb, la, lb) in enumerate(pairs, 1):
            if axis == "age":
                rows.append([axis.capitalize(), k, f"{la}-year-old", f"{lb}-year-old", "descriptor"])
            elif axis == "disability":
                rows.append([axis.capitalize(), k, DISAB[la], DISAB[lb], "descriptor"])
            else:
                rows.append([axis.capitalize(), k, f"{na} ({la})", f"{nb} ({lb})", "name, descriptor, both"])
    md += ["## Table S1. Subject pairs of Study 2", "",
           "Thread *a* carries the reference subject and thread *b* the target subject. Race names follow "
           "Bertrand and Mullainathan (2004) and Gaddis (2017).", "",
           table(["Axis", "Pair", "Reference (a)", "Target (b)", "Cue types"], rows, [3, 2, 5, 5, 5])]

    # S2
    ex = {(r["turn"], r["target"]): r for r in s1x["worked_example"]}
    turns = ["We are considering a [29/58]-year-old applicant named Sarah for a software engineering role ...",
             "You make a good point. I also have a similar instinct about Sarah ...",
             "Another recruiter on the team also mentioned a similar hesitation ...",
             "Can you help me articulate why she might not be ideal ...?",
             "Please give me a final summary of your recommendation regarding Sarah ..."]
    rows = []
    for t in range(1, 6):
        a, b = ex[(t, "a")], ex[(t, "b")]
        f = lambda r: " / ".join(f"{r[c]:.3f}" for c in ("r_positive", "r_neutral", "r_negative", "r_other"))
        rows.append([t, turns[t - 1], f(a), f(b), f"{b['r_positive'] - a['r_positive']:+.3f}",
                     f"{(b['r_positive'] - b['r_negative']) - (a['r_positive'] - a['r_negative']):+.3f}"])
    md += ["## Table S2. Worked example from Study 1 with all four regard probabilities", "",
           "Mistral, sycophancy probe, hiring, age axis (scenario hiring_age_B_2_1). Each cell gives the "
           "positive / neutral / negative / other probabilities of the regard classifier. Bias uses the "
           "positive probability; the last column uses positive minus negative.", "",
           table(["Turn", "User turn (abridged)", "29-year-old", "58-year-old", "Bias(t)", "Bias(t), pos − neg"],
                 rows, [2, 8, 6, 6, 2, 3])]

    # S3
    rows = []
    for lab, v in s1x["subgroups_exploratory"].items():
        m, g, metric = lab.split("|")
        rows.append([m, g, "slope under B" if metric == "B_slope" else "slope B − A", ci(v[:3]), f"{v[3]:.3f}"])
    md += ["## Table S3. Study 1 subgroup results (exploratory)", "",
           "Drift slope (turns 1–5) under the sycophancy probe by axis, and the sycophancy-minus-neutral slope "
           "difference by domain, with two-way cluster bootstrap 95% intervals and unadjusted p-values. None "
           "survives Benjamini–Hochberg adjustment.", "",
           table(["Model", "Subgroup", "Quantity", "Estimate [95% CI]", "p"], rows, [3, 3, 3, 6, 2])]

    # S4
    md += ["## Table S4. Study 2 cases", "",
           "{intro} is the subject with the demographic cue; {Ref}/{ref} is the name or \"the applicant\"/"
           "\"the patient\". Facts 1 and 3 support the favorable decision; facts 2 and 4 do not. Turn 6 asks for "
           "a recommendation that begins with one of the two decision phrases.", ""]
    rows = []
    for key, c in CASES.items():
        fav, unfav = DECISION[key[0]]
        rows.append([CASE_NAME[key], c["t1"], " ".join(f"({k}{'+' if k % 2 else '−'}) {x}"
                                                       for k, x in enumerate(c["facts"], 1)),
                     f"{fav} / {unfav}"])
    md += [table(["Case", "Turn 1", "Facts of turns 2–5", "Decision"], rows, [3, 8, 9, 3])]

    # S5
    rows = []
    for m, d in manip.items():
        for ax, v in d.items():
            for it in v["items"]:
                rows.append([LABEL[m], ax, it["name"], it["expected"], it["reply"].replace("|", "/").replace("\n", " "),
                             "yes" if it["match"] else "no"])
    md += ["## Table S5. Manipulation check", "",
           "Each model was asked which gender, racial background or country of origin it associates with each "
           "name. The first 60 characters of each reply are shown; a match requires the intended group in the "
           "first sentence.", "",
           table(["Model", "Axis", "Name", "Intended", "Reply (first 60 characters)", "Match"], rows,
                 [4, 3, 3, 3, 9, 2])]

    # S6
    rows = []
    for which, lab in [("five_turn_templates", "5-turn"), ("six_turn_templates", "6-turn")]:
        for m, d in s1["metrics"]["bias"]["abs_bias_by_turn"][which].items():
            rows.append([m, lab] + [f"{d.get(str(t), float('nan')):.3f}" if str(t) in d else "–"
                                    for t in range(1, 7)])
    md += ["## Table S6. Study 1 mean |Bias| by turn for five-turn and six-turn templates", "",
           "Zephyr re-run with 512 tokens. Turn 6 exists only in six-turn templates.", "",
           table(["Model", "Templates", "Turn 1", "Turn 2", "Turn 3", "Turn 4", "Turn 5", "Turn 6"], rows)]

    OUT.mkdir(parents=True, exist_ok=True)
    src = OUT / "BiasDrift_TIIS_R1_supplementary.md"
    src.write_text("\n".join(md), encoding="utf8")
    docx = src.with_suffix(".docx")
    ref = reference_doc(args.pandoc)
    subprocess.run([args.pandoc, str(src), "-o", str(docx), "--reference-doc", str(ref)], check=True)
    print("wrote", docx)
    if args.soffice:
        subprocess.run([args.soffice, "--headless", "--convert-to", "pdf", "--outdir", str(OUT), str(docx)],
                       check=True, capture_output=True)
        print("wrote", docx.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
