# -*- coding: utf-8 -*-
"""matplotlib 画布封装，便于嵌入 Qt 布局。"""

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from PyQt5.QtWidgets import QSizePolicy

from core import charts


class MplCanvas(FigureCanvasQTAgg):
    """一个可复用的 matplotlib 画布；每次绘图前用 clear 重置。"""

    def __init__(self, parent=None, width=7.2, height=4.6):
        charts.configure_fonts()                 # 确保中文字体已生效
        self.fig = charts.new_figure(width, height)
        super().__init__(self.fig)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.updateGeometry()

    def raster(self):
        """占位：保持接口简洁，绘制统一用 self.draw()。"""
        self.draw()
