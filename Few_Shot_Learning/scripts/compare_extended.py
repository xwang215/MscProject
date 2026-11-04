# =====================================================================================
# File / 文件: compare_extended.py
# EN: Purpose of this file: put all results of the two study stages side by side. It writes one table of all
#     runs, marks for each family the run with the best VALIDATION macro-F1 (test scores are never used to choose),
#     tests those runs against Swin-Tiny and ResNet-50 with McNemar's exact test and a Holm correction, repeats
#     the error analysis, and draws the comparison figures for the report.
# 中文：本文件的作用：把两个研究阶段的所有结果放在一起比较。它写出一张包含所有运行的表，为每个模型类别标出验证集宏平均 F1
#     最好的运行（从不用测试分数来选择），用 McNemar 精确检验和 Holm 校正把这些运行与 Swin-Tiny、ResNet-50 比较，
#     重复错误分析，并绘制报告所需的对比图。
# EN: Run it after the experiments:  python scripts/compare_extended.py
# 中文：实验结束后运行：  python scripts/compare_extended.py
# =====================================================================================

# --- Block: imports / 代码块：导入 ---
# EN: Tables, JSON, plotting without a screen, arrays, the binomial test and the shared helpers.
# 中文：表格、JSON、无屏幕作图、数组、二项检验和共用工具函数。
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from analyze_errors import conflicting_images
from common import save_json
from metric_common import ROOT, write_table

# --- Block: settings / 代码块：设置 ---
# EN: Result folders, reference models, and one fixed colour per family (validated for colour-blind readers
#     on neighbouring pairs); identity is also written in text, so colour is never the only signal.
# 中文：结果文件夹、参照模型，以及每个模型类别固定的颜色（已验证相邻颜色对色盲读者可区分）；
#     类别同时以文字标出，因此颜色不是唯一的信号。
FOLDERS = ["three", "few_shot_three", "metric_e2e_three", "siamese_three", "dino_three", "yolo_three", "yolo_detect_three"]
REFERENCES = ["swin_tiny", "resnet50"]
COLOURS = {"CNN": "#2a78d6", "ViT": "#eb6834", "VQA": "#1baf7a", "DINO": "#eda100", "Few-shot": "#e87ba4", "Siamese": "#008300", "YOLO": "#6250d6"}
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"


# --- Block: reading results / 代码块：读取结果 ---
# EN: Read every run with its per-image predictions and find the model chosen by validation data in each family.
# 中文：读取每次运行及其逐图像预测，并在每个模型类别中找出按验证集选出的模型。
def load_runs():
    runs = []
    for folder in FOLDERS:
        for path in sorted((ROOT / "results" / folder).glob("*/metrics.json")):
            m = json.loads(path.read_text(encoding="utf-8"))
            with open(path.parent / "test_predictions.csv", encoding="utf-8") as f:
                m["predictions"] = {r["path"]: (r["true"], r["pred"]) for r in csv.DictReader(f)}
            m["folder"] = folder
            runs.append(m)
    return runs


def mark_selected(runs):
    best_in_group = {}
    for m in runs:
        key = m.get("group", m["name"])
        if key not in best_in_group or (m.get("best_val_macro_f1") or -1) > (best_in_group[key].get("best_val_macro_f1") or -1):
            best_in_group[key] = m
    for m in runs:
        m["group_best"] = best_in_group[m.get("group", m["name"])] is m
        m["family_best"] = False
    for family in {m["family"] for m in runs}:
        pool = [m for m in runs if m["family"] == family and m["group_best"] and not m.get("secondary") and m.get("best_val_macro_f1") is not None]
        if pool:
            max(pool, key=lambda m: m["best_val_macro_f1"])["family_best"] = True


# --- Block: McNemar and error analysis / 代码块：McNemar 检验与错误分析 ---
# EN: Exact test on the images where exactly one of two models is right, with a Holm step-down correction.
# 中文：在恰好只有一个模型正确的图像上做精确检验，并进行 Holm 逐步校正。
def mcnemar(a, b):
    common = a["predictions"].keys() & b["predictions"].keys()
    only_a = sum(a["predictions"][x][0] == a["predictions"][x][1] and b["predictions"][x][0] != b["predictions"][x][1] for x in common)
    only_b = sum(b["predictions"][x][0] == b["predictions"][x][1] and a["predictions"][x][0] != a["predictions"][x][1] for x in common)
    return only_a, only_b, (float(binomtest(only_a, only_a + only_b, 0.5).pvalue) if only_a + only_b else 1.0)


def holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p_value"])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, rows[i]["p_value"] * (len(rows) - rank)))
        rows[i]["p_holm"] = round(running, 4)


def error_profile(m, noisy):
    wrong = [(t, q) for t, q in m["predictions"].values() if t != q]
    adjacent = sum(abs(int(t) - int(q)) == 1 for t, q in wrong)
    on_noisy = [t == q for p, (t, q) in m["predictions"].items() if p in noisy]
    on_clean = [t == q for p, (t, q) in m["predictions"].items() if p not in noisy]
    return {"errors": len(wrong), "adjacent_error_share": round(adjacent / max(1, len(wrong)), 3), "accuracy_noisy": round(float(np.mean(on_noisy)), 3), "accuracy_clean": round(float(np.mean(on_clean)), 3)}


# --- Block: figures / 代码块：图片 ---
# EN: A dot-and-interval chart keeps marks thin and shows the uncertainty next to each estimate; each row is
#     named in text and carries its value.
# 中文：点加区间的图形标记细，并在每个估计值旁显示不确定性；每行都用文字命名并标出数值。
def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def figure_overview(rows, path):
    rows = sorted(rows, key=lambda m: m["macro_f1"])
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.6), facecolor=SURFACE)
    style(ax)
    for i, m in enumerate(rows):
        lo, hi = m["ci95"]["macro_f1"]
        ax.plot([lo, hi], [i, i], color=COLOURS[m["family"]], linewidth=2, solid_capstyle="round", zorder=2)
        ax.scatter(m["macro_f1"], i, s=70, color=COLOURS[m["family"]], edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.text(hi + 0.012, i, f"{m['macro_f1']:.3f}", va="center", color=INK, fontsize=9, zorder=4, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1))
    swin = next((m["macro_f1"] for m in rows if m["name"] == "swin_tiny"), None)
    if swin is not None:
        ax.axvline(swin, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.set_yticks(range(len(rows)), [f"{m['name']}  ({m['family']})" for m in rows], color=INK, fontsize=9)
    ax.set_xlim(0.2, 0.95)
    ax.set_xlabel("Macro-F1 on the 156 test images (line: bootstrap 95 % CI; dashed: Swin-Tiny)", color=MUTED, fontsize=9)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=7, label=f) for f, c in COLOURS.items() if any(m["family"] == f for m in rows)]
    ax.legend(handles=handles, loc="lower right", frameon=False, labelcolor=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def figure_kshot(path):
    table = ROOT / "results" / "few_shot_three" / "kshot_curves.csv"
    if not table.exists():
        return
    with open(table, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    backbones = list(dict.fromkeys(r["backbone"] for r in rows))
    methods = {"centroid": ("#2a78d6", "Nearest centroid"), "logreg": ("#eb6834", "Logistic regression"), "protonet_strict": ("#008300", "Prototypical, K labels only"), "protonet": ("#1baf7a", "Prototypical net"), "matching": ("#eda100", "Matching net"), "relation": ("#e87ba4", "Relation net")}
    shots = list(dict.fromkeys(r["shot"] for r in rows))
    fig, axes = plt.subplots(1, len(backbones), figsize=(3.4 * len(backbones), 3.6), sharey=True, facecolor=SURFACE, squeeze=False)
    for ax, backbone in zip(axes[0], backbones):
        style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        for method, (colour, label) in methods.items():
            part = {r["shot"]: r for r in rows if r["backbone"] == backbone and r["method"] == method}
            at = [i for i, s in enumerate(shots) if s in part]
            y = np.array([float(part[shots[i]]["macro_f1_mean"]) for i in at])
            sd = np.array([float(part[shots[i]]["macro_f1_sd"]) for i in at])
            ax.fill_between(at, y - sd, y + sd, color=colour, alpha=0.12, linewidth=0)
            ax.plot(at, y, color=colour, linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE, label=label)
        ax.set_xticks(range(len(shots)), shots, color=MUTED, fontsize=9)
        ax.set_title(backbone, color=INK, fontsize=10)
        ax.set_xlabel("Labelled images per grade (K)", color=MUTED, fontsize=9)
    axes[0, 0].set_ylabel("Macro-F1 on the test images", color=MUTED, fontsize=9)
    axes[0, 0].legend(frameon=False, loc="lower right", labelcolor=INK, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def polyp_table():
    rows = []
    for path in sorted((ROOT / "results" / "yolo_detect").glob("*/metrics.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        rows.append({k: (round(m[k], 4) if isinstance(m[k], float) else m[k]) for k in ["name", "task", "variant", "precision", "recall", "f1", "map50", "map50_95", "parameters_millions", "train_minutes", "epochs", "imgsz", "device"]})
    if rows:
        write_table(ROOT / "results" / "summary_yolo_detection.csv", rows)


def main():
    # --- Block: tables / 代码块：表格 ---
    # EN: One row per run, then the significance tests and error analysis of the chosen models.
    # 中文：每次运行一行，然后是选定模型的显著性检验和错误分析。
    runs = load_runs()
    mark_selected(runs)
    table = []
    for m in sorted(runs, key=lambda r: (r["family"], -r["macro_f1"])):
        ci = m["ci95"]
        table.append({"name": m["name"], "family": m["family"], "folder": m["folder"], "group_best": m["group_best"], "family_best": m["family_best"], "best_val_macro_f1": m.get("best_val_macro_f1"), "accuracy": round(m["accuracy"], 4), "balanced_accuracy": round(m["balanced_accuracy"], 4), "macro_f1": round(m["macro_f1"], 4), "qwk": round(m["qwk"], 4), "mae_grade": round(m["mae_grade"], 4), "within_one_class": round(m["within_one_class"], 4), "acc_ci95": "%.3f-%.3f" % tuple(ci["accuracy"]), "macro_f1_ci95": "%.3f-%.3f" % tuple(ci["macro_f1"]), "qwk_ci95": "%.3f-%.3f" % tuple(ci["qwk"]), "train_minutes": m.get("train_minutes", ""), "device": m.get("device", "")})
    write_table(ROOT / "results" / "summary_extended.csv", table)
    refs = {m["name"]: m for m in runs if m["folder"] == "three" and m["name"] in REFERENCES}
    chosen = [m for m in runs if m["family_best"] and m["name"] not in REFERENCES]
    tests = []
    for m in chosen:
        for ref_name, ref in refs.items():
            a, b, p = mcnemar(m, ref)
            tests.append({"model": m["name"], "family": m["family"], "reference": ref_name, "only_model_correct": a, "only_reference_correct": b, "p_value": round(p, 4)})
    if tests:
        holm(tests)
        write_table(ROOT / "results" / "mcnemar_extended.csv", tests)
    noisy = conflicting_images()
    save_json({m["name"]: error_profile(m, noisy) for m in runs if m["family_best"] or m["name"] in REFERENCES}, ROOT / "results" / "error_analysis_extended.json")
    polyp_table()

    # --- Block: figures / 代码块：图片 ---
    # EN: Overview of the chosen models and the K-shot curves.
    # 中文：选定模型的总览和 K-shot 曲线。
    overview = [m for m in runs if m["family_best"] or (m["folder"] == "three" and m["name"] in REFERENCES)]
    seen, unique = set(), []
    for m in overview:
        if m["name"] not in seen:
            seen.add(m["name"])
            unique.append(m)
    figure_overview(unique, ROOT / "results" / "comparison_extended.png")
    figure_kshot(ROOT / "results" / "few_shot_kshot_curves.png")
    for row in sorted(table, key=lambda r: -r["macro_f1"])[:15]:
        print(row["name"], row["family"], row["macro_f1"], row["family_best"])


# --- Block: script entry / 代码块：脚本入口 ---
# EN: Run main() only when this file is executed directly.
# 中文：只有直接运行本文件时才执行 main()。
if __name__ == "__main__":
    main()
