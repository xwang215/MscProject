# =====================================================================================
# File / 文件: analyze_errors.py
# EN: Purpose of this file: look deeper than the headline scores. For every 3-class model it
#     measures how many mistakes are only one grade away, how the model does on images whose
#     near-duplicates carry a different grade (label noise), and it uses McNemar's exact test
#     to check whether two models really differ on the same test images.
# 中文：本文件的作用：比总体得分看得更深入。对每个三分类模型，统计有多少错误只差一个等级、模型在
#     "近似重复图像却被标成不同等级"（标签噪声）的图像上表现如何，并用 McNemar 精确检验判断两个模型
#     在同一批测试图像上是否真的存在差异。
# EN: Run it after summarize_results.py:  python scripts/analyze_errors.py
# 中文：在 summarize_results.py 之后运行：  python scripts/analyze_errors.py
# =====================================================================================

# --- Block: imports / 代码块：导入 ---
# EN: Tables, JSON, combinations of model pairs and the binomial distribution for McNemar's test.
# 中文：表格、JSON、模型两两组合，以及 McNemar 检验所需的二项分布。
import csv
import itertools
import json

from scipy.stats import binomtest

from common import ROOT, save_json


# --- Block: read helpers / 代码块：读取辅助函数 ---
# EN: Load one model's test predictions, and find images that sit in a "conflicting" similarity group.
# 中文：读取一个模型的测试预测，并找出处于"等级冲突"相似组中的图像。
def read_predictions(folder):
    with open(folder / "test_predictions.csv", encoding="utf-8") as f:
        return {r["path"]: (r["true"], r["pred"]) for r in csv.DictReader(f)}


def conflicting_images():
    out = set()
    with open(ROOT / "data" / "processed" / "similar_pairs.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["grade_a"] != r["grade_b"]:
                out.update([r["a"], r["b"]])
    return out


def main():
    # --- Block: per-model error profile / 代码块：每个模型的错误特征 ---
    # EN: For each model: accuracy, share of errors that are one grade off, and accuracy on noisy vs clean images.
    # 中文：对每个模型：准确率、只差一个等级的错误占比，以及在噪声图像与干净图像上的准确率。
    noisy = conflicting_images()
    folders = sorted(p.parent for p in (ROOT / "results" / "three").glob("*/test_predictions.csv"))
    preds = {f.name: read_predictions(f) for f in folders}
    profile = {}
    for name, p in preds.items():
        wrong = [(t, q) for t, q in p.values() if t != q]
        adjacent = sum(abs(int(t) - int(q)) == 1 for t, q in wrong)
        on_noisy = [t == q for path, (t, q) in p.items() if path in noisy]
        on_clean = [t == q for path, (t, q) in p.items() if path not in noisy]
        profile[name] = {"errors": len(wrong), "adjacent_error_share": round(adjacent / max(1, len(wrong)), 3),
                         "noisy_test_images": len(on_noisy), "accuracy_noisy": round(sum(on_noisy) / max(1, len(on_noisy)), 3),
                         "accuracy_clean": round(sum(on_clean) / max(1, len(on_clean)), 3)}

    # --- Block: McNemar's exact test between every pair of models / 代码块：模型两两之间的 McNemar 精确检验 ---
    # EN: Only images where exactly one of the two models is right carry information; under "no difference"
    #     each model should win about half of them, which a binomial test checks.
    # 中文：只有两个模型中恰好一个答对的图像才有信息量；若两模型无差异，各自应赢下约一半，用二项检验来检查。
    mcnemar = []
    for a, b in itertools.combinations(sorted(preds), 2):
        common_paths = preds[a].keys() & preds[b].keys()
        a_only = sum(preds[a][x][0] == preds[a][x][1] and preds[b][x][0] != preds[b][x][1] for x in common_paths)
        b_only = sum(preds[b][x][0] == preds[b][x][1] and preds[a][x][0] != preds[a][x][1] for x in common_paths)
        pval = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
        mcnemar.append({"model_a": a, "model_b": b, "only_a_correct": a_only, "only_b_correct": b_only, "p_value": round(float(pval), 4)})

    # --- Block: save / 代码块：保存 ---
    # EN: Store everything in results/error_analysis.json and print a short view.
    # 中文：把所有结果保存到 results/error_analysis.json，并打印简要信息。
    save_json({"label_noise_images_total": len(noisy), "per_model": profile, "mcnemar": mcnemar}, ROOT / "results" / "error_analysis.json")
    print(json.dumps(profile, indent=2))
    for m in mcnemar:
        if m["p_value"] < 0.05:
            print("significant:", m)


# --- Block: script entry / 代码块：脚本入口 ---
# EN: Run main() only when this file is executed directly.
# 中文：只有直接运行本文件时才执行 main()。
if __name__ == "__main__":
    main()
