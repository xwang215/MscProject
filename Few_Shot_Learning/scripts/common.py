# File: common.py
# Purpose of this file: Shared helpers for the small-label ulcerative colitis study: manifest loading with a leakage check,
# support-set sampling, metrics and a group bootstrap, result saving and a time budget.
# Used by every other script in this folder.

# Input: data/processed/manifest.csv (columns path, sha256, group, split, grade).
# Output: none by itself; the helpers write metrics.json and predictions.csv for the calling script.

# Block: imports
# Standard library, NumPy and scikit-learn metric functions.
import csv
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

# Block: paths and classes
# Project root, the research_next folder and the three Mayo grades used as classes.
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "research_next"
CLASSES = ["1", "2", "3"]

# Block: file helpers
# Write JSON with a fixed format, and compute a SHA-256 digest of a file.
def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

# Block: manifest rows
# Load grade 1-3 rows and stop if any path, hash or group is shared between splits (leakage).
def rows():
    with (ROOT / "data/processed/manifest.csv").open(encoding="utf-8") as handle:
        data = [r for r in csv.DictReader(handle) if r["grade"] in CLASSES]
    for r in data:
        r["label"] = CLASSES.index(r["grade"])
    for key in ["path", "sha256", "group"]:
        partitions = [{r[key] for r in data if r["split"] == s} for s in ["train", "val", "test"]]
        if any(partitions[i] & partitions[j] for i in range(3) for j in range(i)):
            raise ValueError(f"Split leakage in {key}")
    return data

# Block: support sampling
# Pick shots-per-class training images with a fixed seed, never two from the same similarity group.
def support(data, shots, seed):
    rng = np.random.default_rng(seed)
    selected, used = [], set()
    for label in range(3):
        candidates = [r for r in data if r["split"] == "train" and r["label"] == label]
        rng.shuffle(candidates)
        chosen = []
        for r in candidates:
            if r["group"] not in used:
                chosen.append(r)
                used.add(r["group"])
            if len(chosen) == shots:
                break
        if len(chosen) != shots:
            raise ValueError("Not enough independent training groups for this shot count")
        selected.extend(chosen)
    return selected

# Block: metrics
# Accuracy, balanced accuracy, macro F1, quadratic kappa and the confusion matrix for grades 1-3.
def metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    qwk = float(cohen_kappa_score(y, pred, labels=[0, 1, 2], weights="quadratic"))
    matrix = confusion_matrix(y, pred, labels=[0, 1, 2])
    return {"accuracy": float(accuracy_score(y, pred)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)), "qwk": qwk if np.isfinite(qwk) else None, "mae": float(np.abs(y - pred).mean()), "grade_3_recall": float(matrix[2, 2] / matrix[2].sum()) if matrix[2].sum() else None, "confusion_matrix": matrix.tolist()}

# Block: evaluation
# Metrics plus a 95% accuracy interval from resampling similarity groups (a fixed seed).
def evaluate(query, pred, bootstrap=300):
    y = np.array([r["label"] for r in query])
    pred = np.asarray(pred)
    result = metrics(y, pred)
    groups = sorted({r["group"] for r in query})
    members = {g: [i for i, r in enumerate(query) if r["group"] == g] for g in groups}
    rng, samples = np.random.default_rng(2026), []
    for _ in range(bootstrap):
        idx = np.concatenate([members[g] for g in rng.choice(groups, len(groups), replace=True)])
        samples.append(float((y[idx] == pred[idx]).mean()))
    result["accuracy_group_bootstrap_95ci"] = np.quantile(samples, [0.025, 0.975]).tolist()
    result["ci_scope"] = "Conditional on this support set; similarity groups, not known patients"
    result["test_images"] = len(query)
    return result

# Block: saving results
# Write metrics.json and predictions.csv for one run, tagged with the manifest hash.
def record(path, result, query, pred):
    result["manifest_sha256"] = digest(ROOT / "data/processed/manifest.csv")
    save(path / "metrics.json", result)
    with (path / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "group", "true_grade", "predicted_grade"])
        writer.writerows((r["path"], r["group"], r["grade"], CLASSES[int(p)]) for r, p in zip(query, pred))

# Block: time budget
# Stop a local run with TimeoutError when the allowed minutes are used up.
class Budget:
    def __init__(self, minutes):
        self.start, self.seconds = time.monotonic(), minutes * 60
    def check(self):
        if time.monotonic() - self.start > self.seconds:
            raise TimeoutError("Time budget reached. Continue on a Colab GPU; completed files are retained.")
