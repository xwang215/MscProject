# =====================================================================================
# File / 文件: summarize_results.py
# EN: Purpose of this file: gather every results/<protocol>/<model>/metrics.json into summary
#     CSV tables, and draw the comparison bar charts and confusion matrices used in the report.
# 中文：本文件的作用：把所有 results/<方案>/<模型>/metrics.json 汇总成 CSV 表格，并绘制报告中使用的
#     对比柱状图和混淆矩阵。
# EN: Run it after training:  python scripts/summarize_results.py
# 中文：训练完成后运行：  python scripts/summarize_results.py
# =====================================================================================

# --- Block: imports / 代码块：导入 ---
# EN: Tables, JSON, plotting (without a screen) and arrays.
# 中文：表格、JSON、绘图（无需屏幕）和数组。
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT

# --- Block: settings / 代码块：设置 ---
# EN: One colour per model family and the display order of families.
# 中文：每个模型类别一种颜色，以及类别的显示顺序。
COLOURS = {"CNN": "#2a6f97", "ViT": "#c4553a", "VQA": "#6a8d3a"}
ORDER = {"CNN": 0, "ViT": 1, "VQA": 2}
COLS = ["name", "family", "model", "parameters_millions", "accuracy", "balanced_accuracy", "macro_f1", "qwk", "mae_grade", "within_one_class", "train_minutes", "epochs_run"]


# --- Block: summary table / 代码块：汇总表 ---
# EN: Write one row per model with rounded metrics and bootstrap confidence intervals.
# 中文：每个模型写一行，包含四舍五入后的指标和自助法置信区间。
def write_table(runs, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS + ["acc_ci95", "macro_f1_ci95", "qwk_ci95"])
        for m in runs:
            ci = m.get("ci95", {})
            w.writerow([round(m[c], 4) if isinstance(m.get(c), float) else m.get(c, "") for c in COLS] + ["%.3f-%.3f" % tuple(ci[k]) if k in ci else "" for k in ["accuracy", "macro_f1", "qwk"]])


# --- Block: bar charts / 代码块：柱状图 ---
# EN: Three side-by-side charts (accuracy, macro-F1, QWK) with 95 % CI error bars.
# 中文：三个并排的图（准确率、宏平均 F1、QWK），带 95% 置信区间误差线。
def bar_chart(runs, path, title):
    names = [m["name"] for m in runs]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, key, label in zip(axes, ["accuracy", "macro_f1", "qwk"], ["Accuracy", "Macro-F1", "Quadratic weighted kappa"]):
        vals = [m[key] for m in runs]
        err = np.array([[m[key] - m["ci95"][key][0], m["ci95"][key][1] - m[key]] for m in runs]).T
        ax.bar(names, vals, yerr=err, capsize=3, color=[COLOURS.get(m.get("family"), "grey") for m in runs])
        ax.set_title(label)
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=40)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- Block: confusion matrices / 代码块：混淆矩阵 ---
# EN: One small heat-map per model showing which true grades were predicted as which.
# 中文：每个模型一张小热力图，显示各真实等级被预测成了哪个等级。
def confusion_grid(runs, path):
    fig, axes = plt.subplots(1, len(runs), figsize=(3.2 * len(runs), 3.4))
    for ax, m in zip(np.atleast_1d(axes), runs):
        cm = np.array(m["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, int(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black", fontsize=8)
        ax.set_xticks(range(len(m["classes"])), m["classes"], fontsize=7)
        ax.set_yticks(range(len(m["classes"])), m["classes"], fontsize=7)
        ax.set_title(m["name"], fontsize=9)
        ax.set_xlabel("predicted", fontsize=8)
        ax.set_ylabel("true", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    # --- Block: loop over protocols / 代码块：遍历各评估方案 ---
    # EN: Fine-tuning (3- and 6-class), the linear probe and the learning-rate alternatives are summarised separately.
    # 中文：微调（三分类与六分类）、线性探测和学习率备选实验分别汇总。
    for folder in ["three", "six", "linear_probe_three", "lr_alternatives_three"]:
        files = sorted((ROOT / "results" / folder).glob("*/metrics.json"))
        if not files:
            continue
        runs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        runs.sort(key=lambda m: (ORDER.get(m.get("family"), 3), -m["macro_f1"]))
        write_table(runs, ROOT / "results" / f"summary_{folder}.csv")
        bar_chart(runs, ROOT / "results" / f"comparison_{folder}.png", f"Test-set comparison: {folder} (blue = CNN, red = ViT, green = VQA)")
        confusion_grid(runs, ROOT / "results" / f"confusion_matrices_{folder}.png")
        print(open(ROOT / "results" / f"summary_{folder}.csv", encoding="utf-8").read())


# --- Block: script entry / 代码块：脚本入口 ---
# EN: Run main() only when this file is executed directly.
# 中文：只有直接运行本文件时才执行 main()。
if __name__ == "__main__":
    main()
