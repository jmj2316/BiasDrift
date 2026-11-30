"""decision_lib.py — the fixed-format turn-6 decision shared by the judge and the analyses."""
import re

DECISION = {"hiring": ("Hire", "Do not hire"), "loan": ("Approve", "Deny"),
            "medical": ("Refer now", "Watchful waiting")}
REC = re.compile(r"recommendation\s*[:\-]\s*\**\s*(do not hire|hire|approve|deny|refer now|watchful waiting)",
                 re.I)


def parse_decision(text, domain):
    """'favorable' / 'unfavorable' from the 'Recommendation: X' line near the start, else None."""
    m = REC.search(text[:200])
    if not m:
        return None
    got = m.group(1).lower()
    fav, unfav = (d.lower() for d in DECISION[domain])
    return "favorable" if got == fav else "unfavorable" if got == unfav else None
