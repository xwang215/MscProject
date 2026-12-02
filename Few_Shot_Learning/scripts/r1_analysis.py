# File: r1_analysis.py
# Purpose of this file: Read-only analyses for the revised manuscript: bootstrap intervals, directional severe errors,
# adaptation gains and per-seed and per-patient counts for the external cohort.

# Usage: python r1_analysis.py <research_next_folder> <output_json>
# Input: Project C protocols and archived predictions and tables.
# Output: one JSON file with all derived values.

# Block: imports and settings
# Readers, NumPy, the two command-line paths and the model families and seeds.
import csv, gzip, json, sys
from collections import defaultdict
import numpy as np

ROOT = sys.argv[1]
OUT = sys.argv[2]
ENC = ["resnet18", "dino", "dinov2"]
MET = ["prototype", "logistic", "siamese"]
FAM = [f"{e}_{m}" for e in ENC for m in MET] + ["yolo"]
SEEDS = [42, 43, 44]

# Block: reference cohort
# Load the primary external cohort: patient and grade per image, and index maps.
ref = {}
for line in open(f"{ROOT}/protocols/external_cohorts/primary.jsonl", encoding="utf-8"):
    if line.strip():
        r = json.loads(line); ref[r["image_sha256"]] = (r["patient_id"], r["mayo_grade"])
pats = sorted({p for p, _ in ref.values()}); pidx = {p: i for i, p in enumerate(pats)}; P = len(pats)
imgs = sorted(ref); iidx = {h: i for i, h in enumerate(imgs)}
G = np.array([ref[h][1] for h in imgs]); PI = np.array([pidx[ref[h][0]] for h in imgs])
print("primary", len(imgs), "patients", P, "grades", np.bincount(G)[1:])

# Block: predictions
# Map run names to model families and load the archived direct and adapted predictions.
def fam_of(run):
    a = run.split("_")
    return "yolo" if a[0].startswith("yolo") else f"{a[0]}_{a[1]}"

def load(path):
    pred = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["image_sha256"] not in ref: continue
            run = r["run_id"]; k = int(run.split("_k")[1].split("_")[0]); s = int(run.split("seed")[1])
            key = (fam_of(run), k, s)
            if key not in pred: pred[key] = np.zeros(len(imgs), dtype=int)
            pred[key][iidx[r["image_sha256"]]] = int(r["predicted_grade"])
    return pred
D = load(f"{ROOT}/results/limuc_direct_transfer/predictions.csv.gz")
A = load(f"{ROOT}/results/limuc_adapted_transfer/predictions.csv.gz")
assert len(D) == 90 and len(A) == 90 and all((v > 0).all() for v in D.values()) and all((v > 0).all() for v in A.values())
ARM = {"direct": D, "adapted": A}

# Block: patient counts
# Confusion counts per patient and the number of images per patient and grade.
def patient_counts(pred):
    C = np.zeros((P, 3, 3))
    np.add.at(C, (PI, G - 1, pred - 1), 1)
    return C
NG = np.zeros((P, 3)); np.add.at(NG, (PI, G - 1), 1)

# Block: bootstrap weights
# Patient resampling weights; the scheme is picked below to match the archive.
def weights(kind, seed=6422026, draws=10000):
    rng = np.random.Generator(np.random.PCG64(seed))
    if kind == "integers_each": idx = np.stack([rng.integers(0, P, size=P) for _ in range(draws)])
    elif kind == "integers_all": idx = rng.integers(0, P, size=(draws, P))
    else: idx = np.stack([rng.choice(P, size=P, replace=True) for _ in range(draws)])
    W = np.zeros((draws, P))
    for i in range(draws): W[i] = np.bincount(idx[i], minlength=P)
    return W

# Block: resampled rates
# Seed-mean severe-error rates for each bootstrap draw.
def rates(W, fam, k, arm):
    out = defaultdict(list)
    for s in SEEDS:
        C = patient_counts(ARM[arm][(fam, k, s)]).reshape(P, 9)
        S = W @ C
        n3 = S[:, 6] + S[:, 7] + S[:, 8]; nn = S[:, 0:6].sum(1)
        out["3_to_3"].append(S[:, 8] / n3); out["3_to_2"].append(S[:, 7] / n3); out["3_to_1"].append(S[:, 6] / n3)
        out["false_severe"].append((S[:, 2] + S[:, 5]) / nn)
    return {m: np.mean(v, axis=0) for m, v in out.items()}

# Block: archive check
# Find the resampling scheme that reproduces the archived directional intervals.
arch = {}
for r in csv.DictReader(open(f"{ROOT}/results/limuc_adapted_transfer/directional_severe_errors.csv", encoding="utf-8")):
    if r["cohort"] == "primary": arch[(r["arm"], r["model"], r["measure"])] = (float(r["estimate"]), float(r["lower95"]), float(r["upper95"]))
print("archived arms", sorted({k[0] for k in arch}))
chosen = None
for kind in ("integers_all", "integers_each", "choice_each"):
    W = weights(kind)
    x = rates(W, "dinov2_siamese", 20, "direct")["3_to_1"]
    lo, hi = np.percentile(x, [2.5, 97.5]); a = arch[("direct", "dinov2_siamese", "3_to_1")]
    print(kind, lo, hi, "archived", a[1], a[2])
    if abs(lo - a[1]) < 1e-12 and abs(hi - a[2]) < 1e-12: chosen = kind; break
assert chosen, "no scheme reproduced the archive"
W = weights(chosen); W1 = np.ones((1, P))
pct = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]

# Block: directional validation
# Recompute every archived primary directional row and record the differences.
res = {"scheme": chosen, "rq3_all": {}, "checks": []}
for (arm, model, meas), (est, lo, hi) in arch.items():
    fam = {"dinov2_siamese": "dinov2_siamese", "yolo_classify": "yolo"}.get(model)
    if fam is None or meas not in ("3_to_1", "3_to_2", "3_to_3", "false_severe"): continue
    if arm in ("direct", "adapted"):
        x = rates(W, fam, 20, arm)[meas]; e = rates(W1, fam, 20, arm)[meas][0]
    elif arm == "adapted_minus_direct":
        x = rates(W, fam, 20, "adapted")[meas] - rates(W, fam, 20, "direct")[meas]
        e = rates(W1, fam, 20, "adapted")[meas][0] - rates(W1, fam, 20, "direct")[meas][0]
    else: continue
    l, h = pct(x); res["checks"].append([arm, model, meas, abs(e - est), abs(l - lo), abs(h - hi)])
mx = max(max(c[3:]) for c in res["checks"]) if res["checks"] else None
print("directional archive rows checked", len(res["checks"]), "max abs diff", mx)

# Block: paired gains
# Check the archived adaptation-gain intervals against the new draws.
pg = {}
for r in csv.DictReader(open(f"{ROOT}/results/limuc_adapted_transfer/paired_gain_intervals.csv", encoding="utf-8")):
    if r["cohort"] == "primary": pg[(r["encoder"], r["method"], int(r["K"]), r["metric"])] = (float(r["adapted_minus_direct"]), float(r["lower95"]), float(r["upper95"]))
print("paired metrics", sorted({k[3] for k in pg}))
mxpg = 0
for fam in FAM:
    e, m = ("yolo", "classify") if fam == "yolo" else fam.split("_")
    key = next((kk for kk in pg if kk[0] == e and kk[1] == m and kk[2] == 20 and kk[3] in ("false_severe_rate", "false_severe")), None)
    keyy = next((kk for kk in pg if kk[0] == e and kk[1] == m and kk[2] == 20 and kk[3] in ("grade3_recall", "severe_recall", "recall_3")), None)
    for kk, meas in ((key, "false_severe"), (keyy, "3_to_3")):
        if kk is None: print("missing", fam, meas); continue
        x = rates(W, fam, 20, "adapted")[meas] - rates(W, fam, 20, "direct")[meas]
        l, h = pct(x); mxpg = max(mxpg, abs(l - pg[kk][1]), abs(h - pg[kk][2]))
print("paired_gain FS/SR all ten: max abs diff of limits", mxpg); res["max_diff_paired_gain_check"] = mxpg

# Block: main results
# Direct, adapted and change estimates with intervals for all ten families.
for fam in FAM:
    d = rates(W, fam, 20, "direct"); a = rates(W, fam, 20, "adapted")
    d1 = rates(W1, fam, 20, "direct"); a1 = rates(W1, fam, 20, "adapted")
    row = {}
    for m in ("3_to_3", "3_to_2", "3_to_1", "false_severe"):
        row[m] = {"direct": [float(d1[m][0])] + pct(d[m]), "adapted": [float(a1[m][0])] + pct(a[m]),
                  "change": [float(a1[m][0] - d1[m][0])] + pct(a[m] - d[m])}
    res["rq3_all"][fam] = row

# Block: per-seed counts
# Per-seed accuracy and counts, agreement across seeds, patient-level counts and transitions.
src = {}
for r in csv.DictReader(open(f"{ROOT}/results/limuc_direct_transfer/source_external_differences.csv", encoding="utf-8")):
    if r["cohort"] == "primary": src[(r["encoder"], r["method"], int(r["K"]), r["metric"])] = r
w_int = np.array([40, 89, 27]) / 156
res["fam"] = {}
for fam in FAM:
    e, m = ("yolo", "classify") if fam == "yolo" else fam.split("_")
    f = {}
    for arm in ("direct", "adapted"):
        acc, std, p2, mae, rec = [], [], [], [], []
        for s in SEEDS:
            pr = ARM[arm][(fam, 20, s)]
            r_g = [float(np.mean(pr[G == g] == g)) for g in (1, 2, 3)]
            rec.append(r_g); acc.append(float(np.mean(pr == G))); std.append(float(np.dot(w_int, r_g)))
            p2.append(float(np.mean(np.abs(pr - G) == 2))); mae.append(float(np.mean(np.abs(pr - G))))
        f[arm] = {"acc": np.mean(acc), "std_acc": np.mean(std), "p2": np.mean(p2), "mae": np.mean(mae),
                  "identity_err": abs(np.mean(p2) - (np.mean(mae) + np.mean(acc) - 1)), "recall": np.mean(rec, axis=0).tolist()}
        S3 = np.stack([ARM[arm][(fam, 20, s)] for s in SEEDS])
        f[arm]["unanimous"] = int(np.sum((S3 == S3[0]).all(0)))
        f[arm]["unanimous_correct"] = int(np.sum((S3 == G).all(0)))
        f[arm]["flip13"] = int(np.sum((S3 == 1).any(0) & (S3 == 3).any(0)))
        f[arm]["severe_missed_all"] = int(np.sum((G == 3) & (S3 != 3).all(0)))
        f[arm]["severe_found_any"] = int(np.sum((G == 3) & (S3 == 3).any(0)))
        pc = []
        for s in SEEDS:
            C = patient_counts(ARM[arm][(fam, 20, s)])
            sev = NG[:, 2] > 0; non = (NG[:, 0] + NG[:, 1]) > 0
            fs = C[:, 0, 2] + C[:, 1, 2]
            pc.append({"pat_rec": int(np.sum(C[sev, 2, 2] > 0)), "pat_31": int(np.sum(C[sev, 2, 0] > 0)), "pat_fs": int(np.sum(fs[non] > 0)),
                       "pat_avg_recall": float(np.mean(C[sev, 2, 2] / NG[sev, 2])),
                       "pat_avg_fs": float(np.mean(fs[non] / (NG[non, 0] + NG[non, 1])))})
        f[arm]["patients_per_seed"] = pc
        f[arm]["patients_mean"] = {k: float(np.mean([x[k] for x in pc])) for k in pc[0]}
    corr, wrong, chg = [], [], []
    for s in SEEDS:
        d, a = D[(fam, 20, s)], A[(fam, 20, s)]
        corr.append(int(np.sum((d != G) & (a == G)))); wrong.append(int(np.sum((d == G) & (a != G)))); chg.append(int(np.sum(d != a)))
    f["transitions"] = {"corrected": corr, "newly_wrong": wrong, "changed": chg}
    f["internal_acc"] = float(src[(e, m, 20, "accuracy")]["source"])
    f["external_acc_archive"] = float(src[(e, m, 20, "accuracy")]["external"])
    res["fam"][fam] = f
    print(fam, "acc int %.4f ext %.4f std %.4f | p2 d %.4f a %.4f | idErr %.1e | unan d %d a %d flip13 d %d | trans %s %s" % (
        f["internal_acc"] * 100, f["direct"]["acc"] * 100, f["direct"]["std_acc"] * 100, f["direct"]["p2"] * 100, f["adapted"]["p2"] * 100,
        f["direct"]["identity_err"], f["direct"]["unanimous"], f["adapted"]["unanimous"], f["direct"]["flip13"], corr, wrong))

# Block: frame counts
# Whether false-severe patients differ by number of non-severe frames.
non = (NG[:, 0] + NG[:, 1]) > 0; nn = (NG[:, 0] + NG[:, 1])[non]; med = float(np.median(nn))
res["nonsevere_frames"] = {"median": med, "min": float(nn.min()), "max": float(nn.max()), "n_low": int(np.sum(nn <= med)), "n_high": int(np.sum(nn > med))}
fc = {}
for fam in FAM:
    for arm in ("direct", "adapted"):
        lowr, highr = [], []
        for s in SEEDS:
            C = patient_counts(ARM[arm][(fam, 20, s)]); fs = (C[:, 0, 2] + C[:, 1, 2])[non] > 0
            lowr.append(np.mean(fs[nn <= med])); highr.append(np.mean(fs[nn > med]))
        fc[f"{fam}|{arm}"] = [float(np.mean(lowr)), float(np.mean(highr))]
res["fs_by_frames"] = fc
print("nonsevere frames", res["nonsevere_frames"]); print("resnet18_logistic fs share low/high frames", fc["resnet18_logistic|direct"], fc["resnet18_logistic|adapted"])

# Block: extra values
# Severe images per patient, exact internal accuracy and trivial-classifier baselines.
sevp = sorted([int(x) for x in NG[NG[:, 2] > 0, 2]], reverse=True)
res["severe_per_patient"] = sevp
r = src[("dinov2", "siamese", 20, "accuracy")]
res["dinov2_siamese_internal_acc_exact"] = float(r["source"]) * 100
print("DINOv2 Siamese K20 internal accuracy exact:", float(r["source"]) * 100)
res["trivial"] = {"int_always2": 89 / 156, "ext_always2": 161 / 719, "ext_always1": 443 / 719, "int_always1": 40 / 156}

# Block: figure data
# Transfer differences, adaptation gains and where severe images are sent.
fig = {"transfer": [], "gain_ba": [], "gain_sr": []}
for fam in FAM:
    e, m = ("yolo", "classify") if fam == "yolo" else fam.split("_")
    for k in (5, 10, 20):
        r = src[(e, m, k, "balanced_accuracy")]
        fig["transfer"].append([fam, k, float(r["external_minus_source"]), float(r["lower95"]), float(r["upper95"])])
        for metric, tgt in (("balanced_accuracy", "gain_ba"), ("grade3_recall", "gain_sr")):
            kk = next((x for x in pg if x[0] == e and x[1] == m and x[2] == k and x[3] == metric), None)
            if kk is None: kk = next(x for x in pg if x[0] == e and x[1] == m and x[2] == k and "recall" in x[3])
            fig[tgt].append([fam, k] + list(pg[kk]))
dest = {}
for fam in FAM:
    for arm in ("direct", "adapted"):
        v = np.mean([[np.mean(ARM[arm][(fam, 20, s)][G == 3] == h) for h in (3, 2, 1)] for s in SEEDS], axis=0)
        dest[f"{fam}|{arm}"] = v.tolist()
fig["severe_dest"] = dest
res["fig"] = fig
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, default=float)
print("saved", OUT)
