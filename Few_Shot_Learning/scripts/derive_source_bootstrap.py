# File: derive_source_bootstrap.py
# Purpose of this file: Independent re-implementation of the archived source-group bootstrap (step R1). It reproduces
# the between-cohort and directional intervals and compares them with the archived values.

# Usage: python -I derive_source_bootstrap.py <output_folder>
# Input: Project C research_next protocols and results (read only).
# Output: R1_comparison.csv and R1_summary.json in the given folder.

# Block: imports
# Standard-library readers, paths and NumPy.
import csv, gzip, json, sys
from pathlib import Path
import numpy as np

# Block: constants
# Project paths, number of draws, support seeds, bootstrap seeds and the metric order.
PC = Path("D:/OneDrive/A Graduate/Others/Project C")
RN = PC / "research_next"
DRAWS = 10000
SEEDS = (42, 43, 44)
SEED_RQ1 = 7112026
SEED_DIR_SOURCE = 71132026
METRIC_ORDER = ["accuracy", "balanced_accuracy", "macro_f1", "quadratic_weighted_kappa", "mean_absolute_error", "grade3_recall", "severe_undergrading_rate", "false_severe_rate"]


# Block: source data
# Source test images with their similarity groups, checked against the manifest.
def load_source():
    man = [r for r in csv.DictReader(open(PC / "data/processed/manifest.csv", encoding="utf-8")) if r["split"] == "test" and r["grade"] in ("1", "2", "3")]
    group_of = {r["path"]: r["group"] for r in man}
    gids = sorted({r["group"] for r in man}, key=int)
    return group_of, gids


# Block: external data
# Primary external cohort and the archived direct-transfer predictions.
def load_external():
    ext = [json.loads(line) for line in open(RN / "protocols/external_cohorts/primary.jsonl", encoding="utf-8")]
    pat = {e["image_sha256"]: e["patient_id"] for e in ext}
    y = {e["image_sha256"]: int(e["mayo_grade"]) for e in ext}
    pred = {}
    for r in csv.DictReader(gzip.open(RN / "results/limuc_direct_transfer/predictions.csv.gz", "rt", encoding="utf-8")):
        if r["in_primary"] == "1":
            pred.setdefault(r["run_id"], {})[r["image_sha256"]] = int(r["predicted_grade"])
    pids = sorted(set(pat.values()))
    return pat, y, pred, pids


# Block: confusion per cluster
# Count reference-by-prediction pairs for each group or patient.
def cluster_conf(clusters, truth, guess, order):
    pos = {c: i for i, c in enumerate(order)}
    out = np.zeros((len(order), 3, 3), dtype=np.int64)
    for c, a, b in zip(clusters, truth, guess):
        out[pos[c], a - 1, b - 1] += 1
    return out


# Block: metrics
# Vectorised metrics from confusion counts, for point values and for resampled draws.
def metrics(conf):
    c = conf.astype(float)
    n = c.sum(axis=(-1, -2))
    diag = np.diagonal(c, axis1=-2, axis2=-1)
    rows, cols = c.sum(-1), c.sum(-2)
    rec = diag / rows
    prec = np.where(cols > 0, diag / np.where(cols > 0, cols, 1), 0.0)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.where(prec + rec > 0, prec + rec, 1), 0.0)
    w = np.abs(np.subtract.outer(np.arange(3), np.arange(3))).astype(float)
    expect = rows[..., :, None] * cols[..., None, :] / n[..., None, None]
    return {"accuracy": diag.sum(-1) / n,
            "balanced_accuracy": (rec[..., 0] + rec[..., 1] + rec[..., 2]) / 3,
            "macro_f1": f1.mean(-1),
            "quadratic_weighted_kappa": 1 - (c * w ** 2).sum((-1, -2)) / (expect * w ** 2).sum((-1, -2)),
            "mean_absolute_error": (c * w).sum((-1, -2)) / n,
            "grade3_recall": c[..., 2, 2] / rows[..., 2],
            "severe_undergrading_rate": (c[..., 2, 0] + c[..., 2, 1]) / rows[..., 2],
            "false_severe_rate": (c[..., 0, 2] + c[..., 1, 2]) / (rows[..., 0] + rows[..., 1]),
            "3_to_1": c[..., 2, 0] / rows[..., 2], "3_to_2": c[..., 2, 1] / rows[..., 2], "3_to_3": c[..., 2, 2] / rows[..., 2],
            "severe_undergraded": (c[..., 2, 0] + c[..., 2, 1]) / rows[..., 2], "false_severe": (c[..., 0, 2] + c[..., 1, 2]) / (rows[..., 0] + rows[..., 1])}


# Block: bootstrap weights
# Turn drawn indices into how often each cluster appears in each resample.
def weights(idx, size):
    return np.stack([np.bincount(row, minlength=size) for row in idx])


# Block: source confusion
# Read one archived source run and return its per-group confusion counts.
def source_conf(run, group_of, gids):
    rows = list(csv.DictReader(open(RN / f"results/{run}/predictions.csv", encoding="utf-8")))
    assert len(rows) == 156 and all(group_of[r["path"]] == r["group"] for r in rows)
    return cluster_conf([r["group"] for r in rows], [int(r["true_grade"]) for r in rows], [int(r["predicted_grade"]) for r in rows], gids)


# Block: seed mean
# Equal-weight mean over the three seeds, added in seed order.
def mean3(xs):
    return (xs[0] + xs[1] + xs[2]) / 3


# Block: between-cohort intervals
# External minus source differences with 95% intervals; source draws come first, then external draws.
def between_cohort(group_of, gids, pat, y, pred, pids):
    rng = np.random.default_rng(SEED_RQ1)
    ws = weights(rng.integers(0, len(gids), size=(DRAWS, len(gids))), len(gids))
    we = weights(rng.integers(0, len(pids), size=(DRAWS, len(pids))), len(pids))
    shas = sorted(pat)
    arch = {(r["encoder"], r["method"], int(r["K"]), r["metric"]): r for r in csv.DictReader(open(RN / "results/limuc_direct_transfer/source_external_differences.csv", encoding="utf-8")) if r["cohort"] == "primary"}
    out = []
    for enc, meth in sorted({(k[0], k[1]) for k in arch}):
        for k in (5, 10, 20):
            src_b, ext_b, src_p, ext_p = [], [], [], []
            for s in SEEDS:
                run = f"{enc}_{meth}_k{k}_seed{s}"
                cs = source_conf(run, group_of, gids)
                ce = cluster_conf([pat[h] for h in shas], [y[h] for h in shas], [pred[run][h] for h in shas], pids)
                src_p.append(metrics(cs.sum(0))); ext_p.append(metrics(ce.sum(0)))
                src_b.append(metrics(np.einsum("bg,gij->bij", ws, cs))); ext_b.append(metrics(np.einsum("bg,gij->bij", we, ce)))
            for m in METRIC_ORDER:
                diff = mean3([e[m] for e in ext_b]) - mean3([s_[m] for s_ in src_b])
                lo, hi = np.quantile(diff, [0.025, 0.975])
                a = arch[(enc, meth, k, m)]
                point = mean3([e[m] for e in ext_p]) - mean3([s_[m] for s_ in src_p])
                out.append({"table": "source_external_differences", "row": f"{enc},{meth},K={k},{m}", "archived_point": float(a["external_minus_source"]), "reproduced_point": float(point), "archived_lower95": float(a["lower95"]), "reproduced_lower95": float(lo), "archived_upper95": float(a["upper95"]), "reproduced_upper95": float(hi), "nonfinite_draws": int((~np.isfinite(diff)).sum())})
    return out


# Block: directional source arm
# Severe-error rates and the paired contrast for the two models at 20 shots.
def directional_source(group_of, gids):
    rng = np.random.default_rng(SEED_DIR_SOURCE)
    ws = weights(rng.integers(0, len(gids), size=(DRAWS, len(gids))), len(gids))
    arch = [r for r in csv.DictReader(open(RN / "results/limuc_adapted_transfer/directional_severe_errors.csv", encoding="utf-8")) if r["cohort"] == "source"]
    models = {"dinov2_siamese": "dinov2_siamese_k20_seed{}", "yolo_classify": "yolo_classify_k20_seed{}"}
    boot, point = {}, {}
    for name, pattern in models.items():
        confs = [source_conf(pattern.format(s), group_of, gids) for s in SEEDS]
        bm = [metrics(np.einsum("bg,gij->bij", ws, c)) for c in confs]
        pm = [metrics(c.sum(0)) for c in confs]
        boot[name] = {m: mean3([x[m] for x in bm]) for m in bm[0]}
        point[name] = {m: mean3([x[m] for x in pm]) for m in pm[0]}
    boot["dinov2_siamese_minus_yolo"] = {m: boot["dinov2_siamese"][m] - boot["yolo_classify"][m] for m in boot["yolo_classify"]}
    point["dinov2_siamese_minus_yolo"] = {m: point["dinov2_siamese"][m] - point["yolo_classify"][m] for m in point["yolo_classify"]}
    out = []
    for a in arch:
        d = boot[a["model"]][a["measure"]]
        lo, hi = np.quantile(d, [0.025, 0.975])
        out.append({"table": "directional_severe_errors(source)", "row": f"{a['model']},{a['measure']}", "archived_point": float(a["estimate"]), "reproduced_point": float(point[a["model"]][a["measure"]]), "archived_lower95": float(a["lower95"]), "reproduced_lower95": float(lo), "archived_upper95": float(a["upper95"]), "reproduced_upper95": float(hi), "nonfinite_draws": int((~np.isfinite(d)).sum())})
    return out


# Block: main
# Run both comparisons, add differences to the archive and save the table and summary.
def main(folder):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    group_of, gids = load_source()
    pat, y, pred, pids = load_external()
    assert len(gids) == 127 and len(pids) == 74
    rows = between_cohort(group_of, gids, pat, y, pred, pids) + directional_source(group_of, gids)
    for r in rows:
        r["abs_diff_lower95"] = abs(r["reproduced_lower95"] - r["archived_lower95"]); r["abs_diff_upper95"] = abs(r["reproduced_upper95"] - r["archived_upper95"])
        r["abs_diff_point"] = abs(r["reproduced_point"] - r["archived_point"]); r["bit_identical_interval"] = r["abs_diff_lower95"] == 0 and r["abs_diff_upper95"] == 0
    with open(folder / "R1_comparison.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = {}
    for t in sorted({r["table"] for r in rows}):
        sel = [r for r in rows if r["table"] == t]
        summary[t] = {"rows": len(sel), "bit_identical_intervals": sum(r["bit_identical_interval"] for r in sel), "max_abs_diff_limits": max(max(r["abs_diff_lower95"], r["abs_diff_upper95"]) for r in sel), "max_abs_diff_point": max(r["abs_diff_point"] for r in sel), "nonfinite_draws": sum(r["nonfinite_draws"] for r in sel)}
    summary["target_K20_dinov2_siamese_balanced_accuracy"] = next(r for r in rows if r["row"] == "dinov2,siamese,K=20,balanced_accuracy")
    summary["numpy_version"] = np.__version__
    json.dump(summary, open(folder / "R1_summary.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps(summary, indent=1))


# Block: entry point
# The output folder is the only argument.
if __name__ == "__main__":
    main(sys.argv[1])
