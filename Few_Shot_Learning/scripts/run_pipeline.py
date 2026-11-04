# =====================================================================================
# File / 文件: run_pipeline.py
# EN: Purpose of this file: run the whole study in the right order with one command —
#     data preparation, CNN and Vision Transformer fine-tuning, the linear-probe comparison,
#     the VQA experiments and the final summary. It works the same way on Windows, macOS and Linux.
# 中文：本文件的作用：用一条命令按正确顺序运行整个研究——数据准备、CNN 与视觉 Transformer 微调、
#     线性探测对比、VQA 实验以及最终汇总。在 Windows、macOS 和 Linux 上用法相同。
# EN: Example:  python scripts/run_pipeline.py            (downloads weights from Hugging Face)
#              python scripts/run_pipeline.py --models-dir D:/models   (uses local copies)
# 中文：示例：  python scripts/run_pipeline.py            （从 Hugging Face 下载权重）
#              python scripts/run_pipeline.py --models-dir D:/models   （使用本地副本）
# EN: The default --device auto uses an NVIDIA GPU when one is present (e.g. on Google Colab).
# 中文：默认的 --device auto 在有 NVIDIA GPU 时（如 Google Colab）会使用 GPU。
# =====================================================================================

# --- Block: imports / 代码块：导入 ---
# EN: Tools to parse options, find files and start other Python scripts.
# 中文：用于解析参数、查找文件和启动其他 Python 脚本的工具。
import argparse
import subprocess
import sys
from pathlib import Path

# --- Block: experiment plan / 代码块：实验计划 ---
# EN: Every model with its family and the learning rate used in this study.
# 中文：每个模型及其类别和本研究使用的学习率。
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = [
    ("microsoft/resnet-50", "resnet50", "CNN", "5e-4"),
    ("facebook/convnext-tiny-224", "convnext_tiny", "CNN", "1e-4"),
    ("facebook/deit-small-patch16-224", "deit_small", "ViT", "5e-5"),
    ("microsoft/swin-tiny-patch4-window7-224", "swin_tiny", "ViT", "5e-5"),
    ("facebook/dinov2-small", "dinov2_small", "ViT", "1e-5"),
    ("google/vit-base-patch16-224", "vit_base", "ViT", "3e-5"),
]


# --- Block: helper to run one step / 代码块：运行单个步骤的辅助函数 ---
# EN: Print the command, run it with the same Python, and stop everything if it fails.
# 中文：打印命令，用同一个 Python 运行，失败时停止全部流程。
def run(*args):
    cmd = [sys.executable, str(HERE / args[0]), *args[1:]]
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    # --- Block: options / 代码块：参数 ---
    # EN: Where to find weights and which stages to skip.
    # 中文：权重所在位置以及要跳过的阶段。
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="", help="Folder with org__model sub-folders; empty = download.")
    ap.add_argument("--skip", nargs="*", default=[], choices=["data", "finetune", "probe", "vqa"])
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()
    src = lambda mid: str(Path(args.models_dir) / mid.replace("/", "__")) if args.models_dir else mid

    # --- Block: data preparation / 代码块：数据准备 ---
    # EN: Extract and split HyperKvasir; prepare Kvasir-VQA only if its archive is present.
    # 中文：解压并划分 HyperKvasir；只有存在压缩包时才准备 Kvasir-VQA。
    if "data" not in args.skip:
        run("prepare_dataset.py")
        if list((ROOT / "data" / "raw").glob("kvasir-vqa-uc*.tar")):
            run("prepare_kvasir_vqa.py")

    # --- Block: fine-tuning CNNs and ViTs / 代码块：微调 CNN 与 ViT ---
    # EN: Same split, epochs, augmentation and loss for every model; only the learning rate differs.
    # 中文：每个模型使用相同的划分、轮数、增强与损失函数；只有学习率不同。
    if "finetune" not in args.skip:
        for mid, name, family, lr in MODELS:
            run("train_classifier.py", "--model", src(mid), "--name", name, "--family", family, "--lr", lr, "--device", args.device)

    # --- Block: linear probe / 代码块：线性探测 ---
    # EN: Frozen features + logistic regression for every model (fast second protocol).
    # 中文：对每个模型做冻结特征 + 逻辑回归（快速的第二种方案）。
    if "probe" not in args.skip:
        for mid, name, family, _ in MODELS:
            run("linear_probe.py", "--model", src(mid), "--name", name, "--family", family, "--device", args.device)

    # --- Block: VQA / 代码块：视觉问答 ---
    # EN: ViLT with the three question sets.
    # 中文：使用三种问题集合的 ViLT。
    if "vqa" not in args.skip:
        for mode in ["main", "ordinal", "kvasir"]:
            run("train_vqa.py", "--model", src("dandelin/vilt-b32-finetuned-vqa"), "--mode", mode, "--device", args.device)

    # --- Block: summary / 代码块：汇总 ---
    # EN: Build the tables, figures and error analysis used in the report.
    # 中文：生成报告中使用的表格、图片和错误分析。
    run("summarize_results.py")
    run("analyze_errors.py")


# --- Block: script entry / 代码块：脚本入口 ---
# EN: Run main() only when this file is executed directly.
# 中文：只有直接运行本文件时才执行 main()。
if __name__ == "__main__":
    main()
