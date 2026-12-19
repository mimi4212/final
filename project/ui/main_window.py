# -*- coding: utf-8 -*-
"""主窗口：界面组装、交互逻辑、结果展示与导出。

界面分三栏：
  左栏  文档列表与导入操作
  中栏  六个功能标签页（文档清洗 / 词频 / 关键词 / 相似度 / 统计指标 / 结果导出）
  右栏  参数设置与"开始分析"
计算逻辑全部在 core 包内，窗口只负责调度与展示。
"""

import csv
import math
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QAction, QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog,
    QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit,
    QListWidget, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar,
    QPushButton, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem,
    QTabWidget, QTextBrowser, QVBoxLayout, QWidget,
)

import config
from core import analyzer, charts, engine, io_utils
from core import metrics as metrics_mod
from core import preprocess, similarity
from core.storage import Storage
from ui.canvas import MplCanvas
from ui.workers import AnalysisWorker

APP_TITLE = "文本智能处理与分析工具"
VERSION = "1.0"


class MainWindow(QMainWindow):
    def __init__(self, storage: Storage):
        super().__init__()
        self.storage = storage
        self.documents = []          # [{"id","name","raw","clean","source_type","source_path"}]
        self.result = None           # AnalysisResult
        self.worker = None
        self.stopword_path = str(config.STOPWORD_PATH)

        config.EXPORT_DIR.mkdir(parents=True, exist_ok=True)

        self.setWindowTitle(f"{APP_TITLE}  v{VERSION}")
        self.resize(1380, 880)
        self._build_ui()
        self._build_menu()
        self._apply_style()
        self._restore_documents()
        self._refresh_all()

    # ================================================================ 界面搭建
    def _build_ui(self):
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_left_panel())
        splitter.addWidget(self._build_tabs())
        splitter.addWidget(self._build_param_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([270, 820, 290])
        self.setCentralWidget(splitter)

        self.status_label = QLabel("就绪：可点击「载入示例文档」快速体验")
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.setValue(0)
        self.progress.setVisible(False)
        self.statusBar().addWidget(self.status_label, 1)
        self.statusBar().addPermanentWidget(self.progress)

    def _build_left_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 4, 8)

        title = QLabel("文档列表")
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(title)

        self.doc_list = QListWidget()
        self.doc_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.doc_list.currentRowChanged.connect(self._show_document)
        layout.addWidget(self.doc_list, 1)

        self.btn_import = QPushButton("导入文件")
        self.btn_import.clicked.connect(self._import_files)
        self.btn_paste = QPushButton("粘贴文本")
        self.btn_paste.clicked.connect(self._paste_text)
        row1 = QHBoxLayout()
        row1.addWidget(self.btn_import)
        row1.addWidget(self.btn_paste)
        layout.addLayout(row1)

        self.btn_remove = QPushButton("删除选中")
        self.btn_remove.clicked.connect(self._remove_selected)
        self.btn_clear = QPushButton("清空全部")
        self.btn_clear.clicked.connect(self._clear_all)
        row2 = QHBoxLayout()
        row2.addWidget(self.btn_remove)
        row2.addWidget(self.btn_clear)
        layout.addLayout(row2)

        self.btn_samples = QPushButton("载入示例文档")
        self.btn_samples.clicked.connect(self._load_samples)
        layout.addWidget(self.btn_samples)

        hint = QLabel("支持 TXT / CSV，可多选；\n同一题目最多 4 人选择。")
        hint.setStyleSheet("color: #888888; font-size: 12px;")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        return panel

    def _build_param_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 8, 8, 8)

        group = QGroupBox("参数设置")
        form = QVBoxLayout(group)

        form.addWidget(QLabel("词频图表展示数量"))
        self.topn_spin = QSpinBox()
        self.topn_spin.setRange(5, 100)
        self.topn_spin.setValue(config.TOP_N)
        self.topn_spin.valueChanged.connect(self._sync_topn)
        form.addWidget(self.topn_spin)

        form.addWidget(QLabel("关键词提取数量"))
        self.keyword_spin = QSpinBox()
        self.keyword_spin.setRange(3, 50)
        self.keyword_spin.setValue(config.KEYWORD_N)
        self.keyword_spin.valueChanged.connect(self._sync_keyword_n)
        form.addWidget(self.keyword_spin)

        form.addWidget(QLabel("位置权重系数 α"))
        self.alpha_spin = QDoubleSpinBox()
        self.alpha_spin.setRange(0.0, 2.0)
        self.alpha_spin.setSingleStep(0.1)
        self.alpha_spin.setDecimals(1)
        self.alpha_spin.setValue(config.POSITION_ALPHA)
        form.addWidget(self.alpha_spin)

        form.addWidget(QLabel("相似度建图阈值"))
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.0, 1.0)
        self.threshold_spin.setSingleStep(0.05)
        self.threshold_spin.setDecimals(2)
        self.threshold_spin.setValue(config.SIM_THRESHOLD)
        self.threshold_spin.valueChanged.connect(self._refresh_similarity)
        form.addWidget(self.threshold_spin)

        form.addWidget(QLabel("停用词表"))
        self.stopword_edit = QLineEdit(self.stopword_path)
        self.stopword_edit.setReadOnly(True)
        form.addWidget(self.stopword_edit)
        self.btn_stopword = QPushButton("选择停用词文件")
        self.btn_stopword.clicked.connect(self._choose_stopwords)
        form.addWidget(self.btn_stopword)

        layout.addWidget(group)

        self.btn_run = QPushButton("开始分析")
        self.btn_run.setObjectName("primary")
        self.btn_run.setMinimumHeight(42)
        self.btn_run.clicked.connect(self._start_analysis)
        layout.addWidget(self.btn_run)

        self.btn_default = QPushButton("恢复默认参数")
        self.btn_default.clicked.connect(self._restore_defaults)
        layout.addWidget(self.btn_default)

        note = QLabel(
            "算法说明：\n"
            "· TF-IDF 与余弦相似度均为自行实现\n"
            "· 关键词得分 = TF-IDF × 位置加权 × 区段系数\n"
            "· 修改参数后需重新点击「开始分析」"
        )
        note.setStyleSheet("color: #888888; font-size: 12px;")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch(1)
        return panel

    def _build_tabs(self) -> QWidget:
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_doc_tab(), "文档与清洗")
        self.tabs.addTab(self._build_freq_tab(), "词频统计")
        self.tabs.addTab(self._build_keyword_tab(), "关键词提取")
        self.tabs.addTab(self._build_sim_tab(), "相似度分析")
        self.tabs.addTab(self._build_metric_tab(), "统计指标")
        self.tabs.addTab(self._build_export_tab(), "结果导出")
        return self.tabs

    # ---------------------------------------------------------------- 标签页 1
    def _build_doc_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        row = QHBoxLayout()
        row.addWidget(QLabel("当前文档："))
        self.doc_combo = QComboBox()
        self.doc_combo.currentIndexChanged.connect(self._show_document)
        row.addWidget(self.doc_combo, 1)
        self.btn_reclean = QPushButton("重新清洗")
        self.btn_reclean.clicked.connect(self._reclean_current)
        row.addWidget(self.btn_reclean)
        layout.addLayout(row)

        self.clean_info = QLabel("尚未导入文档")
        self.clean_info.setStyleSheet("color: #666666; font-size: 12px;")
        layout.addWidget(self.clean_info)

        split = QSplitter(Qt.Horizontal)
        left_box = QGroupBox("原文")
        left_layout = QVBoxLayout(left_box)
        self.raw_view = QPlainTextEdit()
        self.raw_view.setReadOnly(True)
        left_layout.addWidget(self.raw_view)
        split.addWidget(left_box)

        right_box = QGroupBox("清洗后（去标签 / 链接 / 控制符，压缩空白）")
        right_layout = QVBoxLayout(right_box)
        self.clean_view = QPlainTextEdit()
        self.clean_view.setReadOnly(True)
        right_layout.addWidget(self.clean_view)
        split.addWidget(right_box)
        split.setSizes([600, 600])
        layout.addWidget(split, 1)
        return page

    # ---------------------------------------------------------------- 标签页 2
    def _build_freq_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        row = QHBoxLayout()
        row.addWidget(QLabel("统计范围："))
        self.freq_scope = QComboBox()
        self.freq_scope.addItem("全部文档汇总")
        self.freq_scope.currentIndexChanged.connect(self._draw_freq)
        row.addWidget(self.freq_scope, 1)
        row.addWidget(QLabel("展示数量："))
        self.freq_top_spin = QSpinBox()
        self.freq_top_spin.setRange(5, 100)
        self.freq_top_spin.setValue(config.TOP_N)
        self.freq_top_spin.valueChanged.connect(self._sync_freq_topn)
        row.addWidget(self.freq_top_spin)
        layout.addLayout(row)

        split = QSplitter(Qt.Vertical)
        self.freq_table = QTableWidget(0, 4)
        split.addWidget(self.freq_table)
        self.freq_canvas = MplCanvas()
        split.addWidget(self.freq_canvas)
        split.setSizes([240, 480])
        layout.addWidget(split, 1)
        return page

    # ---------------------------------------------------------------- 标签页 3
    def _build_keyword_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        row = QHBoxLayout()
        row.addWidget(QLabel("选择文档："))
        self.kw_combo = QComboBox()
        self.kw_combo.currentIndexChanged.connect(self._refresh_keywords)
        row.addWidget(self.kw_combo, 1)
        row.addWidget(QLabel("提取数量："))
        self.kw_top_spin = QSpinBox()
        self.kw_top_spin.setRange(3, 50)
        self.kw_top_spin.setValue(config.KEYWORD_N)
        self.kw_top_spin.valueChanged.connect(self._sync_kw_top_n)
        row.addWidget(self.kw_top_spin)
        layout.addLayout(row)

        split = QSplitter(Qt.Vertical)
        self.kw_table = QTableWidget(0, 7)
        split.addWidget(self.kw_table)
        self.kw_canvas = MplCanvas()
        split.addWidget(self.kw_canvas)
        split.setSizes([260, 440])
        layout.addWidget(split, 1)
        return page

    # ---------------------------------------------------------------- 标签页 4
    def _build_sim_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        row = QHBoxLayout()
        self.btn_heatmap = QPushButton("相似度热力图")
        self.btn_heatmap.clicked.connect(lambda: self._draw_similarity("heatmap"))
        self.btn_tree = QPushButton("层次聚类树状图")
        self.btn_tree.clicked.connect(lambda: self._draw_similarity("tree"))
        self.btn_wordcloud = QPushButton("词云图")
        self.btn_wordcloud.clicked.connect(lambda: self._draw_similarity("wordcloud"))
        row.addWidget(self.btn_heatmap)
        row.addWidget(self.btn_tree)
        row.addWidget(self.btn_wordcloud)
        row.addStretch(1)
        layout.addLayout(row)

        self.sim_info = QLabel("尚未计算")
        self.sim_info.setStyleSheet("color: #666666; font-size: 12px;")
        self.sim_info.setWordWrap(True)
        layout.addWidget(self.sim_info)

        split = QSplitter(Qt.Vertical)
        self.sim_table = QTableWidget(0, 3)
        split.addWidget(self.sim_table)
        self.sim_canvas = MplCanvas()
        split.addWidget(self.sim_canvas)
        split.setSizes([200, 500])
        layout.addWidget(split, 1)
        return page

    # ---------------------------------------------------------------- 标签页 5
    def _build_metric_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        row = QHBoxLayout()
        row.addWidget(QLabel("指标："))
        self.metric_combo = QComboBox()
        self.metric_combo.addItems([
            "M1 词汇丰富度 TTR",
            "M2 词频集中度",
            "M3 关键词区分度",
            "M4 相似度结构",
            "M5 文本结构特征",
        ])
        self.metric_combo.currentIndexChanged.connect(self._draw_metric)
        row.addWidget(self.metric_combo, 1)
        row.addWidget(QLabel("文档："))
        self.metric_doc_combo = QComboBox()
        self.metric_doc_combo.currentIndexChanged.connect(self._draw_metric)
        row.addWidget(self.metric_doc_combo, 1)
        layout.addLayout(row)

        split = QSplitter(Qt.Horizontal)
        self.metric_canvas = MplCanvas()
        split.addWidget(self.metric_canvas)

        self.metric_info = QTextBrowser()
        self.metric_info.setMinimumWidth(320)
        self.metric_info.setHtml("<p style='color:#888'>分析后显示指标说明与数值。</p>")
        split.addWidget(self.metric_info)
        split.setSizes([760, 340])
        layout.addWidget(split, 1)
        return page

    # ---------------------------------------------------------------- 标签页 6
    def _build_export_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        desc = QLabel(
            "导出文件均为 UTF-8-SIG 编码，可直接用 Excel 打开而不乱码。\n"
            "报告第五章的图表数据、第三章的表结构说明均可直接引用这些结果。"
        )
        desc.setWordWrap(True)
        layout.addWidget(desc)

        grid = QHBoxLayout()
        self.btn_exp_clean = QPushButton("导出清洗后文本")
        self.btn_exp_clean.clicked.connect(self._export_clean)
        self.btn_exp_freq = QPushButton("导出词频表 CSV")
        self.btn_exp_freq.clicked.connect(self._export_freq)
        self.btn_exp_kw = QPushButton("导出关键词表 CSV")
        self.btn_exp_kw.clicked.connect(self._export_keywords)
        self.btn_exp_sim = QPushButton("导出相似度矩阵 CSV")
        self.btn_exp_sim.clicked.connect(self._export_similarity)
        for button in (self.btn_exp_clean, self.btn_exp_freq, self.btn_exp_kw, self.btn_exp_sim):
            grid.addWidget(button)
        layout.addLayout(grid)

        self.db_status_label = QLabel("数据库状态：尚未写入")
        self.db_status_label.setStyleSheet("color: #666666; font-size: 12px;")
        layout.addWidget(self.db_status_label)

        self.export_log = QPlainTextEdit()
        self.export_log.setReadOnly(True)
        self.export_log.setPlaceholderText("导出记录会显示在这里……")
        layout.addWidget(self.export_log, 1)
        return page

    # ================================================================ 菜单
    def _build_menu(self):
        menubar = self.menuBar()

        file_menu = menubar.addMenu("文件")
        act_import = QAction("导入文件…", self)
        act_import.setShortcut(QKeySequence.Open)
        act_import.triggered.connect(self._import_files)
        file_menu.addAction(act_import)

        act_paste = QAction("粘贴文本…", self)
        act_paste.triggered.connect(self._paste_text)
        file_menu.addAction(act_paste)

        act_sample = QAction("载入示例文档", self)
        act_sample.triggered.connect(self._load_samples)
        file_menu.addAction(act_sample)

        file_menu.addSeparator()
        act_quit = QAction("退出", self)
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_quit)

        run_menu = menubar.addMenu("分析")
        act_run = QAction("开始分析", self)
        act_run.setShortcut("F5")
        act_run.triggered.connect(self._start_analysis)
        run_menu.addAction(act_run)

        export_menu = menubar.addMenu("导出")
        for text, slot in (
            ("清洗后文本", self._export_clean),
            ("词频表", self._export_freq),
            ("关键词表", self._export_keywords),
            ("相似度矩阵", self._export_similarity),
        ):
            action = QAction(text, self)
            action.triggered.connect(slot)
            export_menu.addAction(action)

        help_menu = menubar.addMenu("帮助")
        act_about = QAction("关于", self)
        act_about.triggered.connect(self._about)
        help_menu.addAction(act_about)

    def _apply_style(self):
        self.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #e2e2e2;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 8px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
            }
            QPushButton {
                padding: 5px 10px;
                border: 1px solid #d5d5d5;
                border-radius: 4px;
                background: #fafafa;
            }
            QPushButton:hover { background: #eef4fd; border-color: #2f6fd0; }
            QPushButton#primary {
                background: #2f6fd0; color: white;
                border: none; font-weight: bold;
            }
            QPushButton#primary:hover { background: #2559ab; }
            QTableWidget { gridline-color: #eeeeee; alternate-background-color: #f7f9fc; }
            QTabWidget::pane { border: 1px solid #e2e2e2; }
        """)

    # ================================================================ 文档管理
    def _restore_documents(self):
        """启动时从数据库恢复已导入文档。"""
        rows = self.storage.list_documents(with_text=True)
        for row in rows:
            self.documents.append({
                "id": row["id"],
                "name": row["name"],
                "raw": row["raw_text"] or "",
                "clean": row["clean_text"] or "",
                "source_type": row["source_type"],
                "source_path": row["source_path"] or "",
            })
        if not self.documents:                      # 首次运行自动载入示例
            self._add_documents(io_utils.load_sample_documents(), silent=True,
                                status="已自动载入示例文档，可直接点击「开始分析」")

    def _add_documents(self, docs, silent=False, status=None):
        added = 0
        for doc in docs:
            clean = preprocess.clean_text(doc.get("raw", ""))
            if not clean.strip():
                continue
            doc_id = self.storage.add_document(
                name=doc["name"],
                raw_text=doc.get("raw", ""),
                clean_text=clean,
                source_type=doc.get("source_type", "txt"),
                source_path=doc.get("source_path", ""),
            )
            self.documents.append({
                "id": doc_id,
                "name": doc["name"],
                "raw": doc.get("raw", ""),
                "clean": clean,
                "source_type": doc.get("source_type", "txt"),
                "source_path": doc.get("source_path", ""),
            })
            added += 1
        if added:
            self.result = None                  # 文档集合变化后旧分析结果失效
        self._refresh_all()
        if added and not silent:
            self.status_label.setText(f"已导入 {added} 篇文档，请重新点击「开始分析」")
        if status:
            self.status_label.setText(status)
        return added

    def _import_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "选择文本文件", str(config.SAMPLE_DIR),
            "文本文件 (*.txt *.csv *.md);;所有文件 (*.*)")
        if not paths:
            return
        docs, errors = [], []
        for path in paths:
            try:
                docs.extend(io_utils.load_file_documents(path))
            except Exception as exc:
                errors.append(f"{Path(path).name}：{exc}")
        if docs:
            self._add_documents(docs)
        if errors:
            QMessageBox.warning(self, "部分文件导入失败", "\n".join(errors))

    def _paste_text(self):
        text, ok = QInputDialog.getMultiLineText(self, "粘贴文本", "请输入要分析的文本：")
        if not ok or not text.strip():
            return
        name, ok = QInputDialog.getText(
            self, "文档命名", "请输入文档名称：",
            QLineEdit.Normal, f"粘贴文本{len(self.documents) + 1}")
        if not ok or not name.strip():
            name = f"粘贴文本{len(self.documents) + 1}"
        self._add_documents([{"name": name.strip(), "raw": text,
                              "source_type": "paste", "source_path": ""}])

    def _load_samples(self):
        samples = io_utils.load_sample_documents()
        if not samples:
            QMessageBox.information(self, "提示", "未找到示例文档，请检查 data/samples 目录。")
            return
        existing = {doc["name"] for doc in self.documents}
        fresh = [doc for doc in samples if doc["name"] not in existing]
        if not fresh:
            QMessageBox.information(self, "提示", "示例文档已全部在列表中。")
            return
        self._add_documents(fresh)

    def _remove_selected(self):
        row = self.doc_list.currentRow()
        if row < 0 or row >= len(self.documents):
            return
        doc = self.documents.pop(row)
        if doc.get("id"):
            self.storage.delete_document(doc["id"])
        self.result = None
        self._refresh_all()
        self.status_label.setText(f"已删除：{doc['name']}")

    def _clear_all(self):
        if not self.documents:
            return
        reply = QMessageBox.question(self, "确认", "将删除全部文档与分析结果，是否继续？")
        if reply != QMessageBox.Yes:
            return
        self.documents.clear()
        self.storage.clear_documents()
        self.result = None
        self._refresh_all()
        self.status_label.setText("已清空全部文档")

    def _choose_stopwords(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择停用词表", str(config.DATA_DIR), "文本文件 (*.txt)")
        if path:
            self.stopword_path = path
            self.stopword_edit.setText(path)

    def _sync_topn(self, value):
        """右侧参数面板与词频页数量控件双向联动。"""
        if self.freq_top_spin.value() != value:
            self.freq_top_spin.blockSignals(True)
            self.freq_top_spin.setValue(value)
            self.freq_top_spin.blockSignals(False)
        self._draw_freq()

    def _sync_freq_topn(self, value):
        if self.topn_spin.value() != value:
            self.topn_spin.blockSignals(True)
            self.topn_spin.setValue(value)
            self.topn_spin.blockSignals(False)
        self._draw_freq()

    def _sync_keyword_n(self, value):
        """右侧参数面板与关键词页数量控件双向联动。"""
        if self.kw_top_spin.value() != value:
            self.kw_top_spin.blockSignals(True)
            self.kw_top_spin.setValue(value)
            self.kw_top_spin.blockSignals(False)
        self._refresh_keywords()

    def _sync_kw_top_n(self, value):
        if self.keyword_spin.value() != value:
            self.keyword_spin.blockSignals(True)
            self.keyword_spin.setValue(value)
            self.keyword_spin.blockSignals(False)
        self._refresh_keywords()

    def _restore_defaults(self):
        self.topn_spin.setValue(config.TOP_N)
        self.freq_top_spin.setValue(config.TOP_N)
        self.keyword_spin.setValue(config.KEYWORD_N)
        self.kw_top_spin.setValue(config.KEYWORD_N)
        self.alpha_spin.setValue(config.POSITION_ALPHA)
        self.threshold_spin.setValue(config.SIM_THRESHOLD)
        self.stopword_path = str(config.STOPWORD_PATH)
        self.stopword_edit.setText(self.stopword_path)

    # ================================================================ 列表与详情
    def _refresh_doc_list(self):
        self.doc_list.blockSignals(True)
        self.doc_list.clear()
        for index, doc in enumerate(self.documents):
            tokens = len(doc["clean"]) if doc.get("clean") else len(doc.get("raw", ""))
            self.doc_list.addItem(f"{index + 1}. {doc['name']}  ({tokens} 字)")
        self.doc_list.blockSignals(False)

    def _fill_combo(self, combo: QComboBox, items, prefix=None):
        combo.blockSignals(True)
        combo.clear()
        if prefix:
            combo.addItem(prefix)
        for item in items:
            combo.addItem(item)
        combo.blockSignals(False)

    def _show_document(self, index):
        if index < 0 or index >= len(self.documents):
            self.raw_view.clear()
            self.clean_view.clear()
            self.clean_info.setText("尚未导入文档")
            return
        doc = self.documents[index]
        self.raw_view.setPlainText(doc.get("raw", ""))
        self.clean_view.setPlainText(doc.get("clean", ""))
        stats = preprocess.clean_stats(doc.get("raw", ""), doc.get("clean", ""))
        self.clean_info.setText(
            f"原文 {stats['raw_chars']} 字 → 清洗后 {stats['clean_chars']} 字，"
            f"去除 {stats['removed_chars']} 字（{stats['removed_ratio']:.1%}），"
            f"原文噪声度 {stats['noise_ratio']:.1%}"
        )
        self.doc_combo.blockSignals(True)
        self.doc_combo.setCurrentIndex(index)
        self.doc_combo.blockSignals(False)

    def _reclean_current(self):
        row = self.doc_list.currentRow()
        if row < 0:
            return
        doc = self.documents[row]
        doc["clean"] = preprocess.clean_text(doc.get("raw", ""))
        if doc.get("id"):
            self.storage.update_document_clean(doc["id"], doc["clean"])
        self._show_document(row)
        self.status_label.setText(f"已重新清洗：{doc['name']}")

    # ================================================================ 分析
    def _collect_params(self) -> dict:
        return {
            "top_n": self.freq_top_spin.value(),
            "keyword_n": self.kw_top_spin.value(),
            "alpha": self.alpha_spin.value(),
            "threshold": self.threshold_spin.value(),
            "stopword_path": self.stopword_path,
        }

    def _start_analysis(self):
        if not self.documents:
            QMessageBox.information(self, "提示", "请先导入文档或载入示例文档。")
            return
        if self.worker and self.worker.isRunning():
            return

        documents = [{"name": doc["name"], "raw": doc.get("raw", "")} for doc in self.documents]
        self.worker = AnalysisWorker(documents, self._collect_params(), self)
        self.worker.progressed.connect(self._on_progress)
        self.worker.done.connect(self._on_done)
        self.worker.failed.connect(self._on_failed)

        self.btn_run.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.status_label.setText("正在分析…")
        self.worker.start()

    def _on_progress(self, percent, message):
        self.progress.setValue(percent)
        self.status_label.setText(message)

    def _on_done(self, result):
        self.result = result
        self.btn_run.setEnabled(True)
        self.progress.setVisible(False)
        self.status_label.setText(
            f"分析完成：{result.doc_count} 篇文档｜词表 {len(result.vocab)} 词｜"
            f"总词数 {result.corpus['total_tokens']}"
        )
        try:
            self.storage.save_analysis(result, [doc.get("id") for doc in self.documents])
            note = "，结果已写入数据库"
        except Exception as exc:
            note = f"，但数据库写入失败：{exc}"
        self.export_log.appendPlainText(
            f"[{datetime.now():%H:%M:%S}] 分析完成，{result.doc_count} 篇文档{note}")
        self._refresh_all()

    def _on_failed(self, message):
        self.btn_run.setEnabled(True)
        self.progress.setVisible(False)
        self.status_label.setText("分析失败")
        QMessageBox.critical(self, "分析失败", message)

    # ================================================================ 刷新展示
    def _refresh_all(self):
        self._refresh_doc_list()
        names = [doc["name"] for doc in self.documents]
        self._fill_combo(self.doc_combo, names)
        self._fill_combo(self.freq_scope, names, prefix="全部文档汇总")
        self._fill_combo(self.kw_combo, names)
        self._fill_combo(self.metric_doc_combo, names)
        if self.documents:
            self.doc_list.setCurrentRow(0)
        self._draw_freq()
        self._refresh_keywords()
        self._refresh_similarity()
        self._draw_metric()
        self._refresh_export_info()

    def _refresh_export_info(self):
        stats = self.storage.stats()
        self.db_status_label.setText(
            f"数据库状态：文档 {stats['documents']} 篇｜词频 {stats['word_freq']} 行｜"
            f"关键词 {stats['keywords']} 行｜相似度 {stats['pairs']} 对")

    def _fill_table(self, table: QTableWidget, headers, rows,
                    widths=None, stretch_columns=(1,)):
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                item = QTableWidgetItem(str(value))
                if c > 0 and (isinstance(value, (int, float)) or c == len(headers) - 1):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                table.setItem(r, c, item)
        table.setAlternatingRowColors(True)
        table.verticalHeader().setVisible(False)
        table.setWordWrap(False)

        header = table.horizontalHeader()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QHeaderView.Interactive)
        if widths:
            for column, width in enumerate(widths[:len(headers)]):
                table.setColumnWidth(column, width)
        else:
            table.resizeColumnsToContents()
        # 让"词语/文档名"这类文本列吸收剩余宽度，数字列保持窄
        for column in stretch_columns:
            if 0 <= column < len(headers):
                header.setSectionResizeMode(column, QHeaderView.Stretch)

    # ---------------------------------------------------------------- 词频
    def _draw_freq(self):
        canvas = self.freq_canvas
        if not self.result:
            charts.placeholder(canvas.fig, "导入文档后点击「开始分析」")
            canvas.draw()
            self._fill_table(self.freq_table, ["排名", "词语", "频次", "占比"], [])
            self.freq_scope.setEnabled(False)
            return
        self.freq_scope.setEnabled(True)

        scope = self.freq_scope.currentIndex()
        if scope <= 0 or scope > self.result.doc_count:
            counter = engine.corpus_counter(self.result)
            title = "全语料高频词分布"
        else:
            counter = self.result.freq[scope - 1]
            title = f"《{self.result.names[scope - 1]}》高频词分布"

        n = min(self.freq_top_spin.value(), len(counter))
        items = counter.most_common(n)
        words = [word for word, _ in items]
        counts = [count for _, count in items]
        total = sum(counter.values()) or 1
        self._fill_table(self.freq_table, ["排名", "词语", "频次", "占比"],
                         [[i, w, c, f"{c / total:.2%}"] for i, (w, c) in enumerate(items, 1)],
                         widths=[56, 120, 80, 100])
        charts.plot_top_words(canvas.fig, words, counts, title=title)
        canvas.draw()

    # ---------------------------------------------------------------- 关键词
    def _refresh_keywords(self):
        canvas = self.kw_canvas
        if not self.result:
            charts.placeholder(canvas.fig, "导入文档后点击「开始分析」")
            canvas.draw()
            self._fill_table(self.kw_table,
                             ["排名", "词语", "综合得分", "TF-IDF", "位置系数", "区段系数", "词频"], [])
            return

        index = self.kw_combo.currentIndex()
        if index < 0 or index >= self.result.doc_count:
            index = 0
        rows = self.result.keywords[index]
        n = self.kw_top_spin.value()
        if n > len(rows):
            # 分析后调大提取数量：按分析时参数即时补算更多关键词
            rows = analyzer.keyword_scores(
                self.result.token_lists[index], self.result.idf, top_n=n,
                alpha=self.result.params.get("alpha", self.alpha_spin.value()))
        else:
            rows = rows[:n]
        self._fill_table(self.kw_table,
                         ["排名", "词语", "综合得分", "TF-IDF", "位置系数", "区段系数", "词频"],
                         [[r["rank"], r["word"], f"{r['score']:.3f}", f"{r['tfidf']:.3f}",
                           f"{r['pos_factor']:.2f}", f"{r['beta']:.1f}", r["freq"]]
                          for r in rows],
                         widths=[56, 110, 100, 90, 86, 86, 76])
        charts.plot_keyword_bar(canvas.fig, rows, top_n=n,
                                title=f"《{self.result.names[index]}》关键词综合得分")
        canvas.draw()

    # ---------------------------------------------------------------- 相似度
    def _refresh_similarity(self):
        if not self.result or self.result.doc_count < 2:
            self.sim_info.setText("至少需要 2 篇文档才能计算相似度。")
            charts.placeholder(self.sim_canvas.fig, "至少导入 2 篇文档")
            self.sim_canvas.draw()
            self._fill_table(self.sim_table, ["文档 A", "文档 B", "余弦相似度"], [])
            return

        threshold = self.threshold_spin.value()
        graph = metrics_mod.graph_stats(self.result.sim_matrix, threshold)
        self.result.graph = graph
        self.sim_info.setText(
            f"阈值 {threshold:.2f} 下：连通分量 {graph['components']} 个｜边 {graph['edges']} 条｜"
            f"图密度 {graph['density']:.3f}｜平均聚类系数 {graph['clustering']:.3f}｜"
            f"平均相似度 {graph['mean_similarity']:.3f}"
        )
        pairs = similarity.similarity_pairs(self.result.sim_matrix, self.result.names, threshold)
        self._fill_table(self.sim_table, ["文档 A", "文档 B", "余弦相似度"],
                         [[p["a"], p["b"], f"{p['score']:.4f}"] for p in pairs[:200]],
                         widths=[220, 220, 130], stretch_columns=(0, 1))
        self._draw_similarity("heatmap")

    def _draw_similarity(self, mode="heatmap"):
        canvas = self.sim_canvas
        if not self.result or self.result.doc_count < 2:
            charts.placeholder(canvas.fig, "至少需要 2 篇文档")
            canvas.draw()
            return

        if mode == "heatmap":
            charts.plot_heatmap(canvas.fig, self.result.sim_matrix, self.result.names)
        elif mode == "tree":
            charts.plot_dendrogram(canvas.fig, self.result.merges, self.result.names)
        else:
            index = min(max(self.kw_combo.currentIndex(), 0), self.result.doc_count - 1)
            charts.render_wordcloud(canvas.fig, dict(self.result.freq[index]),
                                    charts.configure_fonts())
        canvas.draw()

    # ---------------------------------------------------------------- 指标
    def _draw_metric(self):
        canvas = self.metric_canvas
        if not self.result:
            charts.placeholder(canvas.fig, "导入文档后点击「开始分析」")
            canvas.draw()
            self.metric_info.setHtml("<p style='color:#888'>暂无数据。</p>")
            return

        index = self.metric_combo.currentIndex()
        self.metric_doc_combo.setEnabled(index == 2)
        items = self.result.doc_metrics
        names = self.result.names

        if index == 0:
            charts.plot_ttr(canvas.fig, names, [x["ttr"] for x in items],
                            [x["tokens"] for x in items])
            rows = "".join(
                f"<tr><td>{x['name']}</td><td>{x['ttr']:.4f}</td>"
                f"<td>{x['unique']}</td><td>{x['tokens']}</td></tr>" for x in items)
            self.metric_info.setHtml(
                "<p><b>M1 词汇丰富度 TTR</b>＝类符数 / 形符数，反映用词多样性。"
                "数值越接近 1 表示重复越少；短文本天然偏高，需结合词量一起看。</p>"
                "<table border='1' cellspacing='0' cellpadding='4'>"
                "<tr><th>文档</th><th>TTR</th><th>类符</th><th>形符</th></tr>"
                f"{rows}</table>")

        elif index == 1:
            counter = engine.corpus_counter(self.result)
            items_top = counter.most_common(15)
            charts.plot_pareto(canvas.fig, [w for w, _ in items_top], [c for _, c in items_top])
            detail = "".join(
                f"<tr><td>{x['name']}</td><td>{x['top10_ratio']:.2%}</td>"
                f"<td>{x['gini']:.4f}</td></tr>" for x in items)
            self.metric_info.setHtml(
                f"<p><b>M2 词频集中度</b>：全语料 Top10 词占比 {self.result.corpus['top10_ratio']:.2%}，"
                f"基尼系数 {self.result.corpus['gini']:.4f}。帕累托曲线越陡、基尼系数越大，"
                "说明用词越集中、主题越单一。</p>"
                "<table border='1' cellspacing='0' cellpadding='4'>"
                "<tr><th>文档</th><th>Top10 占比</th><th>基尼系数</th></tr>"
                f"{detail}</table>")

        elif index == 2:
            doc_index = min(max(self.metric_doc_combo.currentIndex(), 0), len(names) - 1)
            positive, negative = metrics_mod.keyword_discrimination(
                self.result.vectors[doc_index], self.result.mean_vector, self.result.vocab)
            charts.plot_discrimination(canvas.fig, positive, negative)
            pos_text = "、".join(f"{w}({v:+.3f})" for w, v in positive[:8]) or "无"
            neg_text = "、".join(f"{w}({v:+.3f})" for w, v in negative[:8]) or "无"
            self.metric_info.setHtml(
                f"<p><b>M3 关键词区分度</b>：用本篇 TF-IDF 权重减去全库平均权重，"
                f"衡量词语对《{names[doc_index]}》的区分能力。</p>"
                f"<p>正向偏离（本文特征词）：<br>{pos_text}</p>"
                f"<p>负向偏离（全库常见、本篇偏弱）：<br>{neg_text}</p>")

        elif index == 3:
            charts.plot_similarity_hist(canvas.fig, self.result.sim_matrix,
                                    threshold=self.threshold_spin.value())
            graph = self.result.graph
            self.metric_info.setHtml(
                "<p><b>M4 相似度结构</b>：把相似度矩阵按阈值转成无向图。</p>"
                f"<ul><li>连通分量：{graph.get('components', 0)} 个（话题簇数量）</li>"
                f"<li>边数：{graph.get('edges', 0)} 条</li>"
                f"<li>图密度：{graph.get('density', 0):.4f}</li>"
                f"<li>平均聚类系数：{graph.get('clustering', 0):.4f}</li>"
                f"<li>平均相似度：{graph.get('mean_similarity', 0):.4f}</li></ul>"
                "<p>阈值越低边越密，连通分量越少；阈值过高会退化为孤立点。</p>")

        else:
            charts.plot_sentence_box(canvas.fig, names, [x["sentence_lengths"] for x in items])
            rows = "".join(
                f"<tr><td>{x['name']}</td><td>{x['mean_sentence_len']:.1f}</td>"
                f"<td>{x['long_sentence_ratio']:.2%}</td><td>{x['para_len_std']:.1f}</td></tr>"
                for x in items)
            self.metric_info.setHtml(
                "<p><b>M5 文本结构特征</b>：由平均句长、长句（>40 字）占比、"
                "段落长度标准差刻画行文节奏，可与文本类型（公文/新闻/评论）对照。</p>"
                "<table border='1' cellspacing='0' cellpadding='4'>"
                "<tr><th>文档</th><th>平均句长</th><th>长句占比</th><th>段长标准差</th></tr>"
                f"{rows}</table>")

        canvas.draw()

    # ================================================================ 导出
    def _ensure_result(self) -> bool:
        if not self.result:
            QMessageBox.information(self, "提示", "请先点击「开始分析」。")
            return False
        return True

    def _export_clean(self):
        if not self._ensure_result():
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出清洗后文本", str(config.EXPORT_DIR / "清洗后文本.txt"),
            "文本文件 (*.txt)")
        if not path:
            return
        with open(path, "w", encoding="utf-8-sig") as handle:
            for name, text in zip(self.result.names, self.result.clean_texts):
                handle.write(f"【{name}】\n{text}\n\n")
        self._log(f"已导出清洗文本：{path}")

    def _export_freq(self):
        if not self._ensure_result():
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出词频表", str(config.EXPORT_DIR / "词频表.csv"), "CSV 文件 (*.csv)")
        if not path:
            return
        with open(path, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["文档", "词语", "词频", "TF-IDF", "占比"])
            for i, name in enumerate(self.result.names):
                counter = self.result.freq[i]
                total = sum(counter.values()) or 1
                for word, freq in counter.most_common():
                    tfidf = (1.0 + math.log(freq)) * self.result.idf.get(word, 1.0)
                    writer.writerow([name, word, freq, f"{tfidf:.4f}",
                                     f"{freq / total:.4%}"])
        self._log(f"已导出词频表：{path}")

    def _export_keywords(self):
        if not self._ensure_result():
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出关键词表", str(config.EXPORT_DIR / "关键词表.csv"), "CSV 文件 (*.csv)")
        if not path:
            return
        with open(path, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["文档", "排名", "关键词", "综合得分", "TF-IDF",
                             "位置系数", "区段系数", "词频"])
            for i, name in enumerate(self.result.names):
                for item in self.result.keywords[i]:
                    writer.writerow([name, item["rank"], item["word"],
                                     f"{item['score']:.4f}", f"{item['tfidf']:.4f}",
                                     f"{item['pos_factor']:.4f}", f"{item['beta']:.2f}",
                                     item["freq"]])
        self._log(f"已导出关键词表：{path}")

    def _export_similarity(self):
        if not self._ensure_result():
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出相似度矩阵", str(config.EXPORT_DIR / "相似度矩阵.csv"), "CSV 文件 (*.csv)")
        if not path:
            return
        matrix = self.result.sim_matrix
        with open(path, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["文档"] + self.result.names)
            for i, name in enumerate(self.result.names):
                writer.writerow([name] + [f"{matrix[i, j]:.4f}" for j in range(len(self.result.names))])
        self._log(f"已导出相似度矩阵：{path}")

    def _log(self, text):
        self.export_log.appendPlainText(f"[{datetime.now():%H:%M:%S}] {text}")
        self.status_label.setText(text)

    # ================================================================ 其他
    def _about(self):
        QMessageBox.about(
            self, "关于",
            f"<h3>{APP_TITLE} v{VERSION}</h3>"
            "<p>《面向数据科学的编程语言 Python》大作业</p>"
            "<p>选题 8：基于 Python 的文本智能处理与分析工具</p>"
            "<p>技术栈：PyQt5 + matplotlib + jieba + SQLite + numpy</p>"
            "<p>词频统计、TF-IDF、文本向量、余弦相似度、关键词打分均为自行实现。</p>")

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.worker.quit()
            self.worker.wait(2000)
        event.accept()
