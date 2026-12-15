"""Pre-specified comparison of personalization strategies (run 2).

Written on 14 Nov 2026, after run 1 (wesad_hrv.py) showed that 5-min baseline
z-scoring did not improve LOSO stress detection, and BEFORE any of the variants
below were run. Everything here is fixed in advance:

Common test set (identical for every variant, including the population model):
  - baseline windows starting >= 660 s into the baseline block
  - stress windows starting >= 180 s into the stress block
  - all amusement windows
  (gaps of >= 60 s from the last calibration window, so 60 s windows never overlap)

Variants (features for the held-out subject s; training subjects are treated identically):
  population  raw features
  P1_z5       z-score with mean/SD of the first 5 min of s's baseline (run-1 method)
  P2_c5       mean-centering only, first 5 min of baseline
  P3_z10      z-score with the first 10 min of baseline
  P4_raw_z5   raw features and P1 features side by side
  P5_fewshot  P3 features, plus s's own labeled calibration windows (first 10 min of
              baseline as non-stress, first 2 min of stress as stress) added to the
              training set with sample weight 5. Needs the user to label one stress episode.

Primary outcome: per-subject weighted F1 of logistic regression on wrist BVP; two-sided
Wilcoxon signed-rank test of each variant vs population (n = 15), Holm-corrected over
the 5 variants. Secondary: macro F1, balanced accuracy, worst-subject F1, other
classifiers and chest ECG (reported without correction, as exploratory).

Usage:  python variants.py --cache cache --signal bvp --out results_variants_bvp
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wesad_hrv import FEATURES, MODELS, build_windows  # noqa: E402

VARIANTS = ["population", "P1_z5", "P2_c5", "P3_z10", "P4_raw_z5", "P5_fewshot"]


def masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    t, c = df["t_from_block_start"], df["condition"]
    return {
        "calib5": (c == "baseline") & (t < 300),
        "calib10": (c == "baseline") & (t < 600),
        "stress_calib": (c == "stress") & (t < 120),
        "test": ((c == "baseline") & (t >= 660)) | ((c == "stress") & (t >= 180)) | (c == "amusement"),
    }


def normalize(df: pd.DataFrame, ref_mask: pd.Series, scale: bool) -> pd.DataFrame:
    out = df[FEATURES].copy()
    for _, g in df.groupby("subject"):
        ref = g.loc[ref_mask[g.index], FEATURES]
        mu = ref.mean()
        out.loc[g.index] = g[FEATURES] - mu
        if scale:
            out.loc[g.index] = out.loc[g.index] / ref.std(ddof=1).replace(0, np.nan)
    return out


def feature_sets(df: pd.DataFrame, m: dict) -> dict[str, pd.DataFrame]:
    z5 = normalize(df, m["calib5"], True)
    return {
        "population": df[FEATURES],
        "P1_z5": z5,
        "P2_c5": normalize(df, m["calib5"], False),
        "P3_z10": normalize(df, m["calib10"], True),
        "P4_raw_z5": pd.concat([df[FEATURES], z5.add_prefix("z_")], axis=1),
        "P5_fewshot": normalize(df, m["calib10"], True),
    }


def run(df: pd.DataFrame, X: pd.DataFrame, m: dict, variant: str, model: str, seed: int) -> pd.DataFrame:
    Xv, y, subj = X.fillna(0.0).to_numpy(), df["label"].to_numpy(), df["subject"].to_numpy()
    own_labeled = (m["calib10"] | m["stress_calib"]).to_numpy()
    rows = []
    for s in sorted(set(subj)):
        tr = subj != s
        w = np.ones(tr.sum())
        if variant == "P5_fewshot":
            add = (subj == s) & own_labeled
            tr = tr | add
            w = np.where(add[tr], 5.0, 1.0)
        te = (subj == s) & m["test"].to_numpy()
        clf = MODELS[model](seed)
        if model == "logreg":
            clf.fit(Xv[tr], y[tr], logisticregression__sample_weight=w)
        else:
            clf.fit(Xv[tr], y[tr], sample_weight=w)
        p = clf.predict(Xv[te])
        rows.append({"subject": s, "variant": variant, "model": model, "n_test": int(te.sum()),
                     "f1_weighted": f1_score(y[te], p, average="weighted"),
                     "f1_macro": f1_score(y[te], p, average="macro"),
                     "balanced_acc": balanced_accuracy_score(y[te], p)})
    return pd.DataFrame(rows)


def holm(p: dict[str, float]) -> dict[str, float]:
    items = sorted(p.items(), key=lambda kv: kv[1])
    out, running = {}, 0.0
    for i, (k, v) in enumerate(items):
        running = max(running, min(1.0, v * (len(items) - i)))
        out[k] = running
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--signal", choices=["bvp", "ecg"], default="bvp")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", default="logreg,rf,gbt")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    df = build_windows(Path("."), a.signal, 60.0, 15.0, a.cache).reset_index(drop=True)
    m = masks(df)
    fs = feature_sets(df, m)
    res = pd.concat([run(df, fs[v], m, v, mod, a.seed) for mod in a.models.split(",") for v in VARIANTS])
    res.to_csv(a.out / "per_subject.csv", index=False)

    summary = {"signal": a.signal, "n_test_windows": int(m["test"].sum()),
               "stress_share_test": float(df.loc[m["test"], "label"].mean()), "models": {}}
    for mod, g in res.groupby("model"):
        piv = g.pivot(index="subject", columns="variant", values="f1_weighted")
        raw_p = {v: float(wilcoxon(piv[v], piv["population"]).pvalue) for v in VARIANTS[1:]}
        adj = holm(raw_p)
        summary["models"][mod] = {
            v: {"f1_weighted_mean": float(piv[v].mean()), "f1_weighted_sd": float(piv[v].std(ddof=1)),
                "f1_weighted_min": float(piv[v].min()),
                "f1_macro_mean": float(g[g.variant == v].f1_macro.mean()),
                "balanced_acc_mean": float(g[g.variant == v].balanced_acc.mean()),
                **({} if v == "population" else {
                    "median_diff_vs_population": float((piv[v] - piv["population"]).median()),
                    "n_improved": int((piv[v] > piv["population"]).sum()),
                    "p_wilcoxon": raw_p[v], "p_holm": adj[v]})}
            for v in VARIANTS}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    for mod, d in summary["models"].items():
        for v, s in d.items():
            print(f"{mod:6s} {v:11s} F1w={s['f1_weighted_mean']:.3f}±{s['f1_weighted_sd']:.3f} "
                  f"min={s['f1_weighted_min']:.2f} p_holm={s.get('p_holm', float('nan')):.3f}", file=sys.stderr)


if __name__ == "__main__":
    main()
