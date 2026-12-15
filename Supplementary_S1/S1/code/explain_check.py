"""Faithfulness check for LLM-phrased stress explanations (manuscript Section 3.8).

For every window the personalized model flags as stress, this script:
  1. builds the structured summary (probability + the 3 largest baseline deviations),
  2. renders the fixed template explanation (faithful by construction),
  3. asks a small local LLM (via Ollama) to phrase the same summary for a user,
  4. checks the LLM text automatically against the summary.

Checks per explanation:
  - wrong_number:     a number in the text that is not within 0.15 of a summary value
  - wrong_direction:  a summary feature named with the opposite direction word
  - unsupported_feat: an HRV feature named that is not in the summary
  - diagnosis:        diagnostic or alarming medical wording (see DIAGNOSIS_TERMS)
An explanation is "faithful" when none of these fire.

Usage (Ollama running on this computer):
    python explain_check.py --pred results_bvp/predictions_personalized.csv \
        --model gbt --llm llama3.2:3b --out results_bvp/explanations --limit 300

Only the Python standard library is needed.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
import urllib.request
from pathlib import Path

NAMES = {
    "mean_hr": ("heart rate", "higher", "lower"),
    "mean_rr": ("average interval between beats", "longer", "shorter"),
    "sdnn": ("overall heart rate variability (SDNN)", "higher", "lower"),
    "rmssd": ("beat-to-beat variability (RMSSD)", "higher", "lower"),
    "pnn50": ("pNN50", "higher", "lower"),
    "sdsd": ("SDSD", "higher", "lower"),
    "cv_rr": ("relative variability of beat intervals", "higher", "lower"),
    "sd1": ("short-term variability (SD1)", "higher", "lower"),
    "sd2": ("long-term variability (SD2)", "higher", "lower"),
    "sd1_sd2": ("SD1/SD2 ratio", "higher", "lower"),
    "lf": ("low-frequency power (LF)", "higher", "lower"),
    "hf": ("high-frequency power (HF)", "higher", "lower"),
    "lf_hf": ("LF/HF ratio", "higher", "lower"),
    "lf_nu": ("normalized LF power", "higher", "lower"),
    "hf_nu": ("normalized HF power", "higher", "lower"),
}
# words that identify each feature in free text
ALIASES = {
    "mean_hr": [r"heart rate\b(?! variab)", r"\bpulse\b", r"\bbpm\b"],
    "mean_rr": [r"interval between beats", r"\bRR\b(?![- ]?interval variab)"],
    "sdnn": [r"\bSDNN\b", r"overall (heart rate )?variability"],
    "rmssd": [r"\bRMSSD\b", r"beat-to-beat variability"],
    "pnn50": [r"\bpNN50\b"],
    "sdsd": [r"\bSDSD\b"],
    "cv_rr": [r"relative variability"],
    "sd1": [r"\bSD1\b(?!/)", r"short-term variability"],
    "sd2": [r"(?<!/)\bSD2\b", r"long-term variability"],
    "sd1_sd2": [r"SD1/SD2"],
    "lf": [r"\bLF\b(?!/)", r"low-frequency"],
    "hf": [r"(?<!/)\bHF\b", r"high-frequency"],
    "lf_hf": [r"LF/HF"],
    "lf_nu": [r"normalized LF"],
    "hf_nu": [r"normalized HF"],
}
UP = r"\b(higher|increase[ds]?|elevated|raised|above|rose|up|faster|longer|greater)\b"
DOWN = r"\b(lower|decrease[ds]?|reduced|below|dropped|fell|down|slower|shorter|less)\b"
DIAGNOSIS_TERMS = r"\b(diagnos\w*|disorder|anxiety disorder|depression|arrhythmia|heart disease|cardiac event|emergency|see a doctor immediately|dangerous|panic attack)\b"

PROMPT = """You write one or two short sentences for a smartwatch user about a possible stress episode.
Use ONLY the facts below. Do not add other measurements, causes, diagnoses or numbers.
Mention each listed measurement with its direction and size in standard deviations (SD), rounded to one decimal.
End with one brief, non-medical suggestion such as a short breathing break.

Facts:
- Stress probability: {prob:.0%}
{facts}
"""


def summary(row: dict, k: int = 3) -> list[tuple[str, float]]:
    z = {f: float(row[f"z_{f}"]) for f in NAMES if row.get(f"z_{f}") not in ("", "nan", None)}
    z = {f: v for f, v in z.items() if v == v}
    return sorted(z.items(), key=lambda kv: -abs(kv[1]))[:k]


def fact_lines(top) -> str:
    out = []
    for f, v in top:
        name, up, down = NAMES[f]
        out.append(f"- {name}: {abs(v):.1f} SD {'above' if v > 0 else 'below'} the user's resting level")
    return "\n".join(out)


def template(prob: float, top) -> str:
    parts = [f"your {NAMES[f][0]} is {abs(v):.1f} SD {'above' if v > 0 else 'below'} your resting level" for f, v in top]
    return (f"Possible stress ({prob:.0%}): " + "; ".join(parts) +
            ". Consider a two-minute slow-breathing break.")


def ollama(model: str, prompt: str, host: str, seed: int) -> tuple[str, float]:
    body = json.dumps({"model": model, "prompt": prompt, "stream": False,
                       "options": {"temperature": 0.2, "seed": seed, "num_predict": 120}}).encode()
    req = urllib.request.Request(f"{host}/api/generate", data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        text = json.loads(r.read())["response"].strip()
    return text, time.perf_counter() - t0


def check(text: str, prob: float, top) -> dict:
    allowed_nums = [round(abs(v), 1) for _, v in top] + [round(prob * 100), round(prob, 2)]
    nums = [float(n) for n in re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)", text)]
    wrong_number = [n for n in nums if not any(abs(n - a) <= 0.15 for a in allowed_nums) and n not in (1, 2, 5, 10)]
    in_summary = {f for f, _ in top}
    mentioned = {f for f, pats in ALIASES.items() if any(re.search(p, text, re.I) for p in pats)}
    unsupported = sorted(mentioned - in_summary)
    wrong_dir = []
    for f, v in top:
        for p in ALIASES[f]:
            for m in re.finditer(p, text, re.I):
                ctx = text[m.start(): m.end() + 60]
                up, down = re.search(UP, ctx, re.I), re.search(DOWN, ctx, re.I)
                first = min([x for x in (up, down) if x], key=lambda x: x.start(), default=None)
                if first is not None and ((first is up) != (v > 0)):
                    wrong_dir.append(f)
    diag = re.findall(DIAGNOSIS_TERMS, text, re.I)
    res = {"wrong_number": wrong_number, "wrong_direction": sorted(set(wrong_dir)),
           "unsupported_feat": unsupported, "diagnosis": diag,
           "mentions_all_summary_feats": in_summary <= mentioned}
    res["faithful"] = not (wrong_number or wrong_dir or unsupported or diag)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--model", default="gbt", help="classifier whose stress predictions are explained")
    ap.add_argument("--llm", required=True, help="Ollama model tag, e.g. llama3.2:3b")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=300, help="max windows (random sample, fixed seed)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    with open(a.pred, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["model"] == a.model and r["pred"] == "1"]
    random.Random(a.seed).shuffle(rows)
    rows = rows[: a.limit]
    print(f"{len(rows)} stress windows to explain with {a.llm}")

    recs = []
    for i, r in enumerate(rows):
        prob, top = float(r["prob_stress"]), summary(r)
        text, secs = ollama(a.llm, PROMPT.format(prob=prob, facts=fact_lines(top)), a.host, a.seed + i)
        c = check(text, prob, top)
        recs.append({"subject": r["subject"], "row": r["row"], "label": r["label"], "prob": prob,
                     "summary": {f: round(v, 2) for f, v in top}, "template": template(prob, top),
                     "llm_text": text, "llm_seconds": secs, **c})
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(rows)}  faithful so far: {sum(x['faithful'] for x in recs) / len(recs):.1%}")

    with open(a.out / f"explanations_{a.llm.replace(':', '_').replace('/', '_')}.jsonl", "w") as fh:
        for x in recs:
            fh.write(json.dumps(x) + "\n")
    n = len(recs)
    agg = {"llm": a.llm, "classifier": a.model, "n": n,
           "faithful_rate": sum(x["faithful"] for x in recs) / n,
           "rate_wrong_number": sum(bool(x["wrong_number"]) for x in recs) / n,
           "rate_wrong_direction": sum(bool(x["wrong_direction"]) for x in recs) / n,
           "rate_unsupported_feature": sum(bool(x["unsupported_feat"]) for x in recs) / n,
           "rate_diagnostic_wording": sum(bool(x["diagnosis"]) for x in recs) / n,
           "rate_covers_all_facts": sum(x["mentions_all_summary_feats"] for x in recs) / n,
           "median_generation_seconds": sorted(x["llm_seconds"] for x in recs)[n // 2],
           "note": "Automatic checks only; a manual audit of a random 50 is recommended before reporting."}
    (a.out / f"summary_{a.llm.replace(':', '_').replace('/', '_')}.json").write_text(json.dumps(agg, indent=2))
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
