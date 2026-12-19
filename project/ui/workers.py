# -*- coding: utf-8 -*-
"""后台计算线程。

分词、TF-IDF、相似度矩阵在文档较多时耗时明显，
放到 QThread 中执行，通过信号回传进度，避免界面卡死。
"""

import traceback

from PyQt5.QtCore import QThread, pyqtSignal

from core import engine


class AnalysisWorker(QThread):
    """执行一次完整分析；只读数据、不碰界面控件。"""

    done = pyqtSignal(object)      # AnalysisResult
    failed = pyqtSignal(str)       # 错误信息
    progressed = pyqtSignal(int, str)

    def __init__(self, documents, params, parent=None):
        super().__init__(parent)
        self.documents = documents
        self.params = params

    def run(self):
        try:
            result = engine.analyze(self.documents, self.params, self._on_progress)
            self.done.emit(result)
        except Exception as exc:                    # 任何异常都转成信号，避免线程崩溃
            traceback.print_exc()
            self.failed.emit(str(exc))

    def _on_progress(self, percent, message):
        self.progressed.emit(int(percent), message)
