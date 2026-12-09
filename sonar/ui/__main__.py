# -*- coding: utf-8 -*-
"""
GUI 启动入口 —— python -m sonar.ui

用 pythonw 启动时没有控制台，sys.stdout 是 None，任何 print 都会抛异常；
这里先把标准流接到日志文件，再把未捕获异常变成弹窗，而不是静默消失。
"""
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "运行日志.txt"


def _dropped() -> list[str] | None:
    """
    取启动时带进来的路径。

    两条来源：bat 拖拽走环境变量 SONAR_ARGS（| 分隔，避开命令行引号转义），
    命令行直跑走 argv。都要过一遍 normpath，去掉尾斜杠。
    """
    raw = os.environ.pop("SONAR_ARGS", "") or ""
    paths = [p.strip().strip('"') for p in raw.split("|")]
    paths = [os.path.normpath(p) for p in paths if p.strip()]
    if not paths:
        paths = [os.path.normpath(a) for a in sys.argv[1:] if a.strip()]
    return paths or None


def _redirect():
    if sys.stdout is None or sys.stderr is None:
        try:
            f = open(LOG, "a", encoding="utf-8", buffering=1)
            sys.stdout = sys.stdout or f
            sys.stderr = sys.stderr or f
        except Exception:
            pass


def _fatal(msg: str):
    print(msg)
    try:
        import tkinter as tk
        from tkinter import messagebox
        r = tk.Tk()
        r.withdraw()
        messagebox.showerror("启动失败", msg[:1500])
        r.destroy()
    except Exception:
        pass


def main():
    _redirect()
    try:
        from .app import run
        # 支持把数据文件夹拖到 bat 图标上：路径直接带进界面
        run(_dropped())
    except Exception:
        tb = traceback.format_exc()
        try:
            with open(LOG, "a", encoding="utf-8") as f:
                f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} 未捕获异常 =====\n")
                f.write(tb)
        except Exception:
            pass
        _fatal("程序异常退出：\n\n" + tb.splitlines()[-1] + "\n\n详细堆栈见 运行日志.txt")
        sys.exit(1)


if __name__ == "__main__":
    main()
