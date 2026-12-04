# -*- coding: utf-8 -*-
"""
python -m sonar —— 默认走命令行批量处理。

    python -m sonar 数据目录
    python -m sonar 数据目录 --no-render --force

等价于 python -m sonar.cli 数据目录。
"""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
