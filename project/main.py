# -*- coding: utf-8 -*-
"""程序入口。

运行：python main.py
依赖：PyQt5 / matplotlib / numpy / jieba / wordcloud（可选）
"""

import logging
import sys

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QMessageBox

import config
from core.charts import configure_fonts
from core.storage import Storage
from ui.main_window import MainWindow


def setup_logging():
    """把运行日志同时写到文件，便于排查问题。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(config.LOG_PATH, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def main():
    setup_logging()

    # 高分屏适配，必须在 QApplication 创建之前设置
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setApplicationName("文本智能处理与分析工具")

    font_name = configure_fonts()
    logging.info("中文字体：%s", font_name or "未找到，图表中文可能显示为方块")

    try:
        storage = Storage(config.DB_PATH)
    except Exception as exc:
        QMessageBox.critical(None, "数据库初始化失败", f"{exc}")
        return 1

    window = MainWindow(storage)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
