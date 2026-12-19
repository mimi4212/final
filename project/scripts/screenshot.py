# -*- coding: utf-8 -*-
"""界面截图脚本（离屏渲染，不需要真实显示器）。

用途：
  1) 无人值守地验证界面能否正常构建、分析线程能否跑通；
  2) 一次性生成本报告第四章所需的界面截图。

运行：python scripts/screenshot.py
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt5.QtWidgets import QApplication      # noqa: E402

from core.storage import Storage              # noqa: E402
from ui.main_window import MainWindow         # noqa: E402

OUT_DIR = ROOT / "exports" / "selftest"
TABS = ["文档与清洗", "词频统计", "关键词提取", "相似度分析", "统计指标", "结果导出"]


def pump(app, seconds=1.0):
    """在无事件循环的情况下手动驱动 Qt 事件。"""
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.02)


def wait_result(app, window, timeout=120):
    end = time.time() + timeout
    while window.result is None and time.time() < end:
        app.processEvents()
        time.sleep(0.05)
    return window.result


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    db_path = OUT_DIR / "demo.db"
    if db_path.exists():
        db_path.unlink()

    app = QApplication(sys.argv)
    window = MainWindow(Storage(db_path))
    window.resize(1400, 900)
    window.show()
    pump(app, 1.0)

    print(f"文档数：{len(window.documents)}")
    window._start_analysis()
    result = wait_result(app, window)
    if result is None:
        print("分析超时或失败")
        return 1
    print(f"分析完成：{result.doc_count} 篇，词表 {len(result.vocab)} 词")
    pump(app, 1.5)

    for index, name in enumerate(TABS):
        window.tabs.setCurrentIndex(index)
        pump(app, 1.0)
        path = OUT_DIR / f"界面_{index + 1}_{name}.png"
        window.grab().save(str(path))
        print(f"已保存截图：{path}")

    # 切到相似度页的树状图再截一张
    window.tabs.setCurrentIndex(3)
    window._draw_similarity("tree")
    pump(app, 1.0)
    path = OUT_DIR / "界面_4b_层次聚类.png"
    window.grab().save(str(path))
    print(f"已保存截图：{path}")

    window.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
