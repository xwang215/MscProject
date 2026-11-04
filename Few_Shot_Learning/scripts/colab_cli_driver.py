# =====================================================================================
# File / 文件: colab_cli_driver.py
# EN: Purpose of this file: run the GPU stage on a Colab machine that the laptop controls with the Colab command-line
#     tool. A failed step does not stop the next ones, so a later pass can repeat only what failed. Run it as a
#     detached process: the job then survives if the laptop's connection drops.
# 中文：本文件的作用：在由笔记本电脑通过 Colab 命令行工具控制的 Colab 机器上运行 GPU 阶段。某一步失败不会阻止后续步骤，
#     之后可以只重跑失败的步骤。应作为独立进程运行：这样即使笔记本电脑的连接中断，任务也会继续。
# EN: Example, on the Colab machine:  nohup python scripts/colab_cli_driver.py > driver.out 2>&1 &
# 中文：示例，在 Colab 机器上运行：  nohup python scripts/colab_cli_driver.py > driver.out 2>&1 &
# =====================================================================================

# --- Block: imports / 代码块：导入 ---
# EN: File handling, starting other scripts, and the list of GPU steps.
# 中文：文件处理、启动其他脚本，以及 GPU 步骤列表。
import shutil
import subprocess
import sys
import time
from pathlib import Path

from run_extended import STAGES

# --- Block: locations / 代码块：路径 ---
# EN: The log, the status file and the archive that the laptop downloads.
# 中文：日志、状态文件，以及笔记本电脑要下载的压缩包。
ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "results" / "training_logs" / "logs_colab_extended.txt"
STATUS = ROOT / "colab_driver_status.txt"
ARCHIVE = ROOT.parent / "colab_extended_results"


def main():
    # --- Block: run the steps / 代码块：运行各步骤 ---
    # EN: Run each step, record its exit code, and archive the results so that a lost machine costs little.
    # 中文：运行每一步，记录退出码，并打包结果，这样即使机器丢失，损失也很小。
    steps = STAGES["gpu"]
    for i, step in enumerate(steps, 1):
        begin = time.time()
        cmd = [sys.executable, str(ROOT / "scripts" / step[0]), *step[1:]]
        with open(LOG, "a", encoding="utf-8") as log:
            log.write(">> " + " ".join(step) + "\n")
            log.flush()
            code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        minutes = (time.time() - begin) / 60
        with open(STATUS, "a", encoding="utf-8") as f:
            f.write(f"{i}/{len(steps)} exit {code} {minutes:.1f} min  {' '.join(step)}\n")
        shutil.make_archive(str(ARCHIVE), "zip", str(ROOT), "results")


# --- Block: script entry / 代码块：脚本入口 ---
# EN: Run main() only when this file is executed directly.
# 中文：只有直接执行本文件时才运行 main()。
if __name__ == "__main__":
    main()
