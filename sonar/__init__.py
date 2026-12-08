# -*- coding: utf-8 -*-
"""
sonar —— 声呐弱目标轨迹提取系统

所有源码都在这一个包里，包外面没有散落的模块。

分层（import 方向只能自上而下）
    入口    cli.py          命令行
            app.py          单批出图 + 人工复核（老 1-运行 / 2-人工复核 用这个）
            ui/             图形界面
    调度    batch.py        任务队列、进度事件、失败隔离、断点续跑
    处理    engine.py       单阵流程 + 结果缓存
            verify.py       场景参考答案 vs 系统检出
            report.py       Excel 输出报告、CSV
    算法    core/           读取 · 显著度 · 检测 · 关联 · 剔除 · 评估
            viz/            三栏图渲染
    基础    config.py       参数、预设、缓存版本号
            data.py         发现、配对、体检、缓存键
            review.py       人工复核（删/恢复轨迹）

用法
    python -m sonar 数据目录                  # 等于 python -m sonar.cli
    python -m sonar.ui                        # 图形界面
    python -m sonar.app 数据.npz --review     # 单批 + 复核
"""
import logging

# SimHei 没有 bold 字重，matplotlib 会反复刷 findfont 警告；画面已回退到常规字重
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

__version__ = "2.1.0"
