"""Reproducible HRV stress-detection experiment on WESAD.

Compares a population model with a baseline-personalized model, using HRV
features only, under leave-one-subject-out (LOSO) validation.

Usage:
    python wesad_hrv.py --wesad /path/to/WESAD --out results/
    python wesad_hrv.py --wesad /path/to/WESAD --out results/ --signal ecg

Inputs: the WESAD folder as distributed (S2/S2.pkl ... S17/S17.pkl).
Outputs (in --out):
    windows.csv          one row per window: subject, label, condition, features
    per_subject.csv      F1 per subject, per model, per setting
    predictions_personalized.csv  out-of-fold predictions with baseline z-scores
    summary.json         mean/SD scores, Wilcoxon tests, latency, model sizes
    run_info.json        versions, arguments, random seed

Everything is deterministic for a given seed.
"""
from __future__ import annotations

import argparse
import json
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import signal as sps
from scipy.interpolate import interp1d
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FS_CHEST = 700  # WESAD RespiBAN sampling rate (ECG, labels)
FS_BVP = 64     # WESAD Empatica E4 BVP sampling rate
LABEL_NAMES = {1: "baseline", 2: "stress", 3: "amusement"}
SUBJECTS = [f"S{i}" for i in range(2, 18) if i != 12]  # S1 and S12 are absent

FEATURES = [
    "mean_hr", "mean_rr", "sdnn", "rmssd", "pnn50", "sdsd", "cv_rr",
    "sd1", "sd2", "sd1_sd2", "lf", "hf", "lf_hf", "lf_nu", "hf_nu",
]


# ---------------------------------------------------------------- peaks
def detect_beats_ecg(ecg: np.ndarray, fs: int = FS_CHEST) -> np.ndarray:
    """R-peak times (s) from chest ECG: band-pass, derivative energy, peak picking."""
    b, a = sps.butter(3, [5 / (fs / 2), 15 / (fs / 2)], btype="band")
    x = sps.filtfilt(b, a, ecg)
    energy = np.convolve(np.diff(x, prepend=x[0]) ** 2, np.ones(int(0.12 * fs)) / int(0.12 * fs), "same")
    peaks, _ = sps.find_peaks(energy, distance=int(0.3 * fs), height=np.percentile(energy, 90) * 0.3)
    # refine each peak to the local maximum of the filtered ECG
    half = int(0.05 * fs)
    refined = [p - half + int(np.argmax(np.abs(x[max(p - half, 0):p + half]))) for p in peaks]
    return np.unique(np.clip(refined, 0, len(ecg) - 1)) / fs


def detect_beats_bvp(bvp: np.ndarray, fs: int = FS_BVP) -> np.ndarray:
    """Pulse-peak times (s) from wrist BVP (PPG): band-pass 0.7-3.5 Hz, peak picking."""
    b, a = sps.butter(3, [0.7 / (fs / 2), 3.5 / (fs / 2)], btype="band")
    x = sps.filtfilt(b, a, bvp)
    peaks, _ = sps.find_peaks(x, distance=int(0.33 * fs), prominence=np.std(x) * 0.3)
    return peaks / fs


def clean_rr(beat_times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RR intervals (ms) with their times; drops physiologically implausible and ectopic beats."""
    rr = np.diff(beat_times) * 1000.0
    t = beat_times[1:]
    ok = (rr > 300) & (rr < 2000)
    rr, t = rr[ok], t[ok]
    if len(rr) < 5:
        return rr, t
    med = pd.Series(rr).rolling(11, center=True, min_periods=3).median().to_numpy()
    ok = np.abs(rr - med) < 0.2 * med  # 20 % deviation from local median = ectopic/artifact
    return rr[ok], t[ok]


# ---------------------------------------------------------------- features
def hrv_features(rr: np.ndarray) -> dict | None:
    if len(rr) < 20:
        return None
    d = np.diff(rr)
    sdnn = np.std(rr, ddof=1)
    sdsd = np.std(d, ddof=1)
    sd1 = np.sqrt(0.5) * sdsd
    sd2 = np.sqrt(max(2 * sdnn**2 - 0.5 * sdsd**2, 1e-9))
    # spectral: resample tachogram at 4 Hz, Welch PSD
    t = np.cumsum(rr) / 1000.0
    fs_i = 4.0
    tt = np.arange(t[0], t[-1], 1 / fs_i)
    lf = hf = np.nan
    if len(tt) > 64:
        rr_i = interp1d(t, rr, kind="cubic")(tt)
        f, p = sps.welch(rr_i - rr_i.mean(), fs=fs_i, nperseg=min(256, len(rr_i)))
        lf = np.trapezoid(p[(f >= 0.04) & (f < 0.15)], f[(f >= 0.04) & (f < 0.15)])
        hf = np.trapezoid(p[(f >= 0.15) & (f < 0.40)], f[(f >= 0.15) & (f < 0.40)])
    return {
        "mean_hr": 60000.0 / np.mean(rr), "mean_rr": np.mean(rr), "sdnn": sdnn,
        "rmssd": np.sqrt(np.mean(d**2)), "pnn50": np.mean(np.abs(d) > 50) * 100,
        "sdsd": sdsd, "cv_rr": sdnn / np.mean(rr), "sd1": sd1, "sd2": sd2,
        "sd1_sd2": sd1 / sd2, "lf": lf, "hf": hf, "lf_hf": lf / hf if hf else np.nan,
        "lf_nu": lf / (lf + hf) if (lf + hf) else np.nan,
        "hf_nu": hf / (lf + hf) if (lf + hf) else np.nan,
    }


def extract_subject(fh, cache: Path, subject: str) -> None:
    """Read one WESAD pickle from an open binary stream and cache beat times and labels.

    Caching lets the 1 GB pickles be processed one at a time (e.g. streamed with
    `unzip -p WESAD.zip WESAD/S2/S2.pkl | python wesad_hrv.py --extract S2 --cache c`).
    """
    d = pickle.load(fh, encoding="latin1")
    labels = np.asarray(d["label"]).ravel().astype(np.int8)
    ecg = np.asarray(d["signal"]["chest"]["ECG"], dtype=np.float64).ravel()
    bvp = np.asarray(d["signal"]["wrist"]["BVP"], dtype=np.float64).ravel()
    del d
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache / f"{subject}.npz", labels=labels,
                        beats_ecg=detect_beats_ecg(ecg), beats_bvp=detect_beats_bvp(bvp))


def load_subject(root: Path, s: str, sig: str, cache: Path | None):
    if cache is not None and (cache / f"{s}.npz").exists():
        z = np.load(cache / f"{s}.npz")
        labels, beats = z["labels"], z[f"beats_{sig}"]
    else:
        f = root / s / f"{s}.pkl"
        if not f.exists():
            return None
        with open(f, "rb") as fh:
            d = pickle.load(fh, encoding="latin1")
        labels = np.asarray(d["label"]).ravel()
        beats = (detect_beats_ecg(np.asarray(d["signal"]["chest"]["ECG"]).ravel()) if sig == "ecg"
                 else detect_beats_bvp(np.asarray(d["signal"]["wrist"]["BVP"]).ravel()))
    rr, t = clean_rr(beats)
    return rr, t, labels


def segment_conditions(labels: np.ndarray) -> list[tuple[int, float, float]]:
    """Contiguous (label, start_s, end_s) blocks for labels 1-3."""
    out, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            if labels[start] in LABEL_NAMES:
                out.append((int(labels[start]), start / FS_CHEST, i / FS_CHEST))
            start = i
    return out


def build_windows(root: Path, sig: str, win: float, step: float, cache: Path | None = None) -> pd.DataFrame:
    rows = []
    for s in SUBJECTS:
        got = load_subject(root, s, sig, cache)
        if got is None:
            print(f"  missing {s}, skipped", file=sys.stderr)
            continue
        rr, t, labels = got
        for lab, a, b in segment_conditions(labels):
            for w0 in np.arange(a, b - win + 1e-9, step):
                m = (t >= w0) & (t < w0 + win)
                feats = hrv_features(rr[m])
                if feats is None:
                    continue
                rows.append({"subject": s, "condition": LABEL_NAMES[lab],
                             "label": int(lab == 2), "t_start": w0,
                             "t_from_block_start": w0 - a, **feats})
        print(f"  {s}: {sum(r['subject'] == s for r in rows)} windows", file=sys.stderr)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- personalization
def personalize(df: pd.DataFrame, calib_s: float) -> tuple[pd.DataFrame, pd.Series]:
    """Z-score every feature against the subject's own resting baseline.

    Only the first `calib_s` seconds of each subject's baseline block are used
    for the statistics; those calibration windows are excluded from testing.
    No stress labels are used, so this is label-free calibration.
    """
    out = df.copy()
    is_calib = (df["condition"] == "baseline") & (df["t_from_block_start"] + 0 < calib_s)
    for s, g in df.groupby("subject"):
        ref = g[is_calib[g.index]]
        mu, sd = ref[FEATURES].mean(), ref[FEATURES].std(ddof=1).replace(0, np.nan)
        out.loc[g.index, FEATURES] = (g[FEATURES] - mu) / sd
    return out, is_calib


MODELS = {
    "logreg": lambda seed: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "rf": lambda seed: RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5,
                                              class_weight="balanced", n_jobs=1, random_state=seed),
    "gbt": lambda seed: HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=200,
                                                      class_weight="balanced", random_state=seed),
}


def loso(df: pd.DataFrame, test_mask: pd.Series, model: str, seed: int, feats: list[str],
         preds: list | None = None) -> pd.DataFrame:
    res = []
    X = df[feats].fillna(0.0).to_numpy()
    y = df["label"].to_numpy()
    for s in sorted(df["subject"].unique()):
        tr = (df["subject"] != s).to_numpy()
        te = ((df["subject"] == s) & test_mask).to_numpy()
        clf = MODELS[model](seed).fit(X[tr], y[tr])
        p = clf.predict(X[te])
        if preds is not None:
            preds.append(pd.DataFrame({"row": np.flatnonzero(te), "subject": s, "model": model,
                                       "label": y[te], "pred": p, "prob_stress": clf.predict_proba(X[te])[:, 1]}))
        res.append({"subject": s, "n": int(te.sum()), "n_stress": int(y[te].sum()),
                    "f1_weighted": f1_score(y[te], p, average="weighted"),
                    "f1_macro": f1_score(y[te], p, average="macro"),
                    "precision_stress": precision_score(y[te], p, zero_division=0),
                    "recall_stress": recall_score(y[te], p, zero_division=0),
                    "balanced_acc": balanced_accuracy_score(y[te], p)})
    return pd.DataFrame(res)


def latency(df: pd.DataFrame, seed: int, rr_example: np.ndarray, reps: int = 500) -> dict:
    """Median wall-clock time for feature extraction and single-window inference on this machine."""
    X = df[FEATURES].fillna(0.0).to_numpy()
    y = df["label"].to_numpy()
    out = {}
    t0 = time.perf_counter_ns()
    for _ in range(reps):
        hrv_features(rr_example)
    out["feature_extraction_ms"] = (time.perf_counter_ns() - t0) / reps / 1e6
    for m in MODELS:
        clf = MODELS[m](seed).fit(X, y)
        x1 = X[:1]
        clf.predict(x1)
        ts = []
        for _ in range(reps):
            a = time.perf_counter_ns(); clf.predict(x1); ts.append(time.perf_counter_ns() - a)
        out[f"{m}_inference_ms_median"] = float(np.median(ts) / 1e6)
        out[f"{m}_model_bytes"] = len(pickle.dumps(clf))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wesad", type=Path, help="folder containing S2 ... S17 (not needed with a full --cache)")
    ap.add_argument("--cache", type=Path, help="folder of per-subject beat caches (SX.npz)")
    ap.add_argument("--extract", metavar="SUBJECT", help="read one pickle from stdin into --cache, then exit")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--signal", choices=["bvp", "ecg"], default="bvp", help="bvp = wrist PPG (default), ecg = chest")
    ap.add_argument("--window", type=float, default=60.0, help="window length in seconds")
    ap.add_argument("--step", type=float, default=15.0, help="window step in seconds")
    ap.add_argument("--calib", type=float, default=300.0, help="seconds of resting baseline used for personalization")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.extract:
        extract_subject(sys.stdin.buffer, a.cache, a.extract)
        print(f"cached {a.extract}", file=sys.stderr)
        return
    a.out.mkdir(parents=True, exist_ok=True)

    print("Extracting windows ...", file=sys.stderr)
    df = build_windows(a.wesad or Path("."), a.signal, a.window, a.step, a.cache)
    df.to_csv(a.out / "windows.csv", index=False)

    pdf, is_calib = personalize(df, a.calib)
    test_mask = ~is_calib  # identical test windows for every setting
    settings = {
        "population": (df, FEATURES),
        "personalized": (pdf, FEATURES),
        # ablation: personalized features without spectral (LF/HF) terms
        "personalized_time_only": (pdf, [f for f in FEATURES if f not in {"lf", "hf", "lf_hf", "lf_nu", "hf_nu"}]),
    }
    per, summary = [], {"scores": {}, "wilcoxon_personalized_vs_population": {}}
    oof = []  # out-of-fold predictions of the personalized setting, used by the explanation check
    for setting, (data, feats) in settings.items():
        for m in MODELS:
            r = loso(data, test_mask, m, a.seed, feats, oof if setting == "personalized" else None
                     ).assign(setting=setting, model=m)
            per.append(r)
            summary["scores"][f"{setting}/{m}"] = {
                k: {"mean": float(r[k].mean()), "sd": float(r[k].std(ddof=1))}
                for k in ["f1_weighted", "f1_macro", "precision_stress", "recall_stress", "balanced_acc"]}
            print(f"{setting:24s} {m:7s} F1w={r.f1_weighted.mean():.3f}±{r.f1_weighted.std():.3f}", file=sys.stderr)
    per = pd.concat(per)
    oof = pd.concat(oof)
    z = pdf.reset_index(drop=True)[FEATURES].add_prefix("z_")
    oof.join(z, on="row").to_csv(a.out / "predictions_personalized.csv", index=False)
    per.to_csv(a.out / "per_subject.csv", index=False)

    for m in MODELS:
        x = per[(per.setting == "personalized") & (per.model == m)].sort_values("subject").f1_weighted.to_numpy()
        y = per[(per.setting == "population") & (per.model == m)].sort_values("subject").f1_weighted.to_numpy()
        st = wilcoxon(x, y)
        summary["wilcoxon_personalized_vs_population"][m] = {
            "n_subjects": len(x), "median_diff": float(np.median(x - y)),
            "statistic": float(st.statistic), "p_value": float(st.pvalue)}

    rr_example = np.random.default_rng(a.seed).normal(800, 50, int(a.window / 0.8))
    summary["latency_this_machine"] = latency(pdf, a.seed, rr_example)
    summary["n_windows"] = int(len(df)); summary["n_test_windows"] = int(test_mask.sum())
    summary["class_balance_test"] = float(df.loc[test_mask, "label"].mean())
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (a.out / "run_info.json").write_text(json.dumps({
        "args": {k: str(v) for k, v in vars(a).items()}, "python": sys.version,
        "platform": platform.platform(), "processor": platform.processor(),
        "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "pandas": pd.__version__}, indent=2))
    print(f"Done. Results in {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
