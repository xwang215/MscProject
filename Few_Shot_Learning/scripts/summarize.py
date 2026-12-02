# File: summarize.py
# Purpose of this file: Summarise all completed runs into a table, an aggregate file and a learning-curve figure,
# without treating repeated predictions as independent observations.

# Input: research_next/results/*/metrics.json.
# Output: results/summary.csv, results/aggregate.json and results/learning_curve.png.

# Block: imports
# Standard library, NumPy and the shared helpers.
import csv
import json
from collections import defaultdict
import numpy as np
from common import BASE, save

# Block: main
# Collect runs, write the tables and draw the figure.
def main():
    # Block: collect runs
    # Read every metrics.json that belongs to a model experiment.
    runs = []
    for path in sorted((BASE / "results").glob("*/metrics.json")):
        result = json.loads(path.read_text())
        if "shots" in result:
            runs.append(result)
    if not runs:
        raise SystemExit("No completed model experiments: run feature extraction and fewshot.py first")
    # Block: per-run table
    # One row per run with the main metrics.
    fields = ["encoder", "method", "shots", "seed", "accuracy", "balanced_accuracy", "macro_f1", "qwk", "mae", "grade_3_recall"]
    with (BASE / "results/summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runs)
    # Block: aggregate
    # Mean and spread across the support-set seeds for each encoder, method and shot count.
    groups = defaultdict(list)
    for result in runs:
        groups[(result["encoder"], result["method"], result["shots"])].append(result)
    aggregate = []
    for (encoder, method, shots), values in groups.items():
        scores = [v["accuracy"] for v in values]
        aggregate.append({"encoder": encoder, "method": method, "shots": shots, "runs": len(values), "accuracy_mean": float(np.mean(scores)), "accuracy_sd_across_support_sets": float(np.std(scores, ddof=1)) if len(scores) > 1 else None})
    save(BASE / "results/aggregate.json", aggregate)
    # Block: learning curve
    # Plot mean accuracy against training images per class, with seed spread as error bars.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axis = plt.subplots(figsize=(10, 5))
    for encoder, method in sorted({(v["encoder"], v["method"]) for v in aggregate}):
        points = sorted([v for v in aggregate if v["encoder"] == encoder and v["method"] == method], key=lambda v: v["shots"])
        axis.errorbar([p["shots"] for p in points], [p["accuracy_mean"] for p in points], yerr=[p["accuracy_sd_across_support_sets"] or 0 for p in points], label=f"{encoder} {method}", marker="o")
    axis.set(xlabel="Training images per class", ylabel="Test accuracy", ylim=(0, 1), title="Low-label adaptation; error bars show support-set SD")
    axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(BASE / "results/learning_curve.png", dpi=160)
    plt.close(fig)

if __name__ == "__main__":
    main()
