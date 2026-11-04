# =====================================================================================
# File / 文件: run_extended.py
# EN: Purpose of this file: run the follow-up study in the right order. Stage "local" holds the experiments
#     on frozen features, which a laptop CPU finishes in under 30 minutes; stage "gpu" holds the trainings
#     that need a GPU (see colab/UC_extended_colab.ipynb); stage "summary" builds the tables and figures.
# 中文：本文件的作用：按正确顺序运行后续研究。"local" 阶段是基于冻结特征的实验，笔记本 CPU 在 30 分钟内可以完成；
#     "gpu" 阶段是需要 GPU 的训练（见 colab/UC_extended_colab.ipynb）；"summary" 阶段生成表格和图片。
# EN: Example:  python scripts/run_extended.py --stage local
# 中文：示例：  python scripts/run_extended.py --stage local
# =====================================================================================

# --- Block: imports / 代码块：导入 ---
# EN: Options, starting other Python scripts and finding files.
# 中文：命令行参数、启动其他 Python 脚本以及查找文件。
import argparse
import subprocess
import sys
from pathlib import Path

# --- Block: experiment plan / 代码块：实验计划 ---
# EN: Every step of each stage, in order. The polyp detector runs before the classifiers that reuse its backbone.
# 中文：每个阶段按顺序列出的所有步骤。息肉检测器要先于复用其主干的分类器运行。
HERE = Path(__file__).resolve().parent
PROBES = [("google/vit-base-patch16-224", "vit_base", "ViT"), ("facebook/deit-small-patch16-224", "deit_small", "ViT")]
LOCAL = [["linear_probe.py", "--model", m, "--name", n, "--family", f] for m, n, f in PROBES] + [["few_shot.py"], ["siamese.py"], ["dino_study.py", "--mode", "probe"], ["dino_study.py", "--mode", "attention"]]
DETECT = [["yolo_detect.py", "--task", "polyp", "--variant", v] for v in ["baseline", "cfa", "cfa_ca", "cfa_ca_pc3"]] + [["yolo_detect.py", "--task", "uc", "--variant", v] for v in ["baseline", "cfa_ca"]]
VARIANTS = ["yolo11n_cls", "yolo11s_cls", "yolov8s_cls", "yolov5s_plain", "yolov5s_semantic", "yolov5s_listen", "yolov5s_semantic_listen", "yolov5s_polyp_plain", "yolov5s_polyp_semantic"]
CLASSIFY = [["yolo_classify.py", "--variant", v, "--lr", lr] for v in VARIANTS for lr in ["1e-4", "5e-4", "1e-3"]]
DINO = [["dino_study.py", "--mode", "finetune", "--model", m, "--unfreeze", "2", "--lr", lr] for m in ["dino_vits16", "dinov2_small"] for lr in ["1e-5", "5e-5"]] + [["dino_study.py", "--mode", "ssl", "--epochs", "20"]]
METRIC = [["metric_e2e.py", "--method", k, "--backbone", b, "--unfreeze", "2"] for k in ["protonet", "siamese"] for b in ["dinov2_small", "swin_tiny"]]
STAGES = {"local": LOCAL, "gpu": DETECT + CLASSIFY + DINO + METRIC, "summary": [["summarize_results.py"], ["analyze_errors.py"], ["compare_extended.py"]]}


def main():
    # --- Block: run the steps / 代码块：运行各步骤 ---
    # EN: Start each step with the same Python and stop everything if one fails.
    # 中文：用同一个 Python 启动每一步，任何一步失败就全部停止。
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(STAGES), required=True)
    args = ap.parse_args()
    for step in STAGES[args.stage]:
        cmd = [sys.executable, str(HERE / step[0]), *step[1:]]
        print(">>", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=HERE.parent)


# --- Block: script entry / 代码块：脚本入口 ---
# EN: Run main() only when this file is executed directly.
# 中文：只有直接运行本文件时才执行 main()。
if __name__ == "__main__":
    main()
