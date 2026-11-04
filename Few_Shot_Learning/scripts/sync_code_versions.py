# =====================================================================================
# File / 文件: sync_code_versions.py
# EN: Purpose of this file: keep the two versions of the code identical in behaviour. scripts_annotated/ is the master
#     copy; this tool writes scripts/ from it by removing the comment at the end of each code line, then checks
#     that both versions parse to the same program and that every annotated code line has both comments.
# 中文：本文件的作用：使两个版本的代码行为完全相同。scripts_annotated/ 是主版本；本工具通过删除每行代码末尾的注释
#     由它写出 scripts/，然后检查两个版本解析出相同的程序，并检查带注释版本的每行代码都有两种语言的注释。
# EN: Run it after any code change:  python scripts_annotated/sync_code_versions.py
# 中文：每次改动代码后运行：  python scripts_annotated/sync_code_versions.py
# =====================================================================================

# --- Block: imports / 代码块：导入 ---
# EN: Program parsing, text patterns and file paths.
# 中文：程序解析、文本模式和文件路径。
import ast
import re
from pathlib import Path

# --- Block: constants / 代码块：常量 ---
# EN: Project folder and the pattern of a per-line comment.
# 中文：项目文件夹和逐行注释的模式。
ROOT = Path(__file__).resolve().parents[1]
TRAILING = re.compile(r"\s+# EN: .*$")


def main():
    # --- Block: regenerate and check / 代码块：重新生成并检查 ---
    # EN: Stand-alone comment lines stay; only comments after code are removed.
    # 中文：独立的注释行保留；只删除代码之后的注释。
    problems = 0
    for master in sorted((ROOT / "scripts_annotated").glob("*.py")):
        text = master.read_text(encoding="utf-8")
        lines = text.splitlines()
        code = [line for line in lines if line.strip() and not line.lstrip().startswith("#")]
        missing = [line for line in code if "# EN:" not in line or "中文：" not in line]
        plain = "\n".join(TRAILING.sub("", line) if not line.lstrip().startswith("#") else line for line in lines) + "\n"
        (ROOT / "scripts" / master.name).write_text(plain, encoding="utf-8", newline="\n")
        same = ast.dump(ast.parse(text)) == ast.dump(ast.parse(plain))
        print(f"{master.name:26s} same program: {same}  lines without both comments: {len(missing)}")
        problems += (not same) + len(missing)
    print("ALL OK" if not problems else f"{problems} PROBLEM(S)")


# --- Block: script entry / 代码块：脚本入口 ---
# EN: Run main() only when this file is executed directly.
# 中文：只有直接运行本文件时才执行 main()。
if __name__ == "__main__":
    main()
