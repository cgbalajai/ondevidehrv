# Supplementary Material S1

Code and results for "Does Resting-Baseline Personalization Improve Heart Rate Variability Stress Detection for Unseen Users?"

## Contents
- `code/wesad_hrv.py`: beat detection, RR cleaning, 60 s HRV features, run 1 (population vs 5-min baseline z-score, leave-one-subject-out).
- `code/variants.py`: run 2. Its docstring is the pre-specified analysis plan (variants P1 to P5, common test set, primary outcome, Holm correction), written before any variant was run.
- `code/explain_check.py`: language-model explanation generation (Ollama) and the automatic faithfulness checker.
- `results/run1`, `results/run2`: per-subject scores, summaries and run configuration for wrist PPG and chest ECG.
- `results/windows_*.csv`: the 15 HRV features for every window.
- `explanations/explanations_llama3.2_3b.jsonl`: the 200 generated explanations with checker flags.
- `explanations/manual_audit_50.md`: the per-item record of the 50-item audit.

## Reproduce
WESAD is not redistributed here. Download it from https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html and unzip it so that the folder contains `S2/S2.pkl` to `S17/S17.pkl`. Then, with Python 3.10 or newer:

    pip install -r code/requirements.txt
    python code/wesad_hrv.py --wesad /path/to/WESAD --cache cache --out results_bvp --signal bvp
    python code/wesad_hrv.py --wesad /path/to/WESAD --cache cache --out results_ecg --signal ecg
    python code/variants.py --cache cache --signal bvp --out results_variants_bvp
    python code/variants.py --cache cache --signal ecg --out results_variants_ecg

`explain_check.py` needs a local Ollama server with the `llama3.2:3b` model.
