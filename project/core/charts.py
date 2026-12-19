# -*- coding: utf-8 -*-
"""图表绘制模块。

统一封装 matplotlib 绘图，界面层只负责把 fig 交给 canvas 渲染。
注意：本模块只生成图像，不做任何计算，保证"算法 / 展示"分离。
"""

import numpy as np
from matplotlib import font_manager, rcParams
from matplotlib.figure import Figure

import config
from core import hierarchy

# 统一的配色，保持界面风格一致
PRIMARY = "#2f6fd0"
SECONDARY = "#8ab4f8"
ACCENT = "#e8873a"
GRID_COLOR = "#e6e6e6"

_font_name = None


def configure_fonts() -> str:
    """探测系统中可用的中文字体并写入 rcParams，返回字体名。"""
    global _font_name
    if _font_name is not None:
        return _font_name

    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = ""
    for name in config.CJK_FONT_CANDIDATES:
        if name in available:
            chosen = name
            break

    if chosen:
        rcParams["font.sans-serif"] = [chosen] + config.CJK_FONT_CANDIDATES
        rcParams["font.family"] = "sans-serif"
    rcParams["axes.unicode_minus"] = False      # 负号正常显示
    _font_name = chosen
    return chosen


def _style(ax):
    """统一坐标轴风格：去掉上/右边框，加浅色横向网格。"""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)


def _short(name: str, limit: int = 12) -> str:
    """文档名过长时截断，避免坐标轴标签挤压。"""
    name = name.rsplit(".", 1)[0] if "." in name else name
    return name if len(name) <= limit else name[:limit - 1] + "…"


def placeholder(fig, message: str):
    """无数据时的占位提示。"""
    fig.clear()
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center",
            fontsize=13, color="#999999")


def plot_top_words(fig, words, counts, title="高频词分布"):
    """横向柱状图：Top-N 高频词。"""
    fig.clear()
    ax = fig.add_subplot(111)
    if not words:
        ax.axis("off")
        return
    y = np.arange(len(words))[::-1]
    ax.barh(y, counts, color=PRIMARY, height=0.65)
    ax.set_yticks(y)
    ax.set_yticklabels(words)
    ax.set_xlabel("出现次数")
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for value, pos in zip(counts, y):
        ax.text(value, pos, f" {value}", va="center", fontsize=9, color="#444444")


def plot_pareto(fig, words, counts, title="词频集中度（帕累托图）"):
    """柱状 + 累计占比折线，用于展示词频集中程度。"""
    fig.clear()
    ax = fig.add_subplot(111)
    if not words:
        ax.axis("off")
        return

    x = np.arange(len(words))
    ax.bar(x, counts, color=SECONDARY, label="出现次数")
    ax.set_xticks(x)
    ax.set_xticklabels(words, rotation=45, ha="right")
    ax.set_ylabel("出现次数")
    _style(ax)

    total = sum(counts) or 1
    cumulative = np.cumsum(counts) / total * 100
    ax2 = ax.twinx()
    ax2.plot(x, cumulative, color=ACCENT, marker="o", markersize=4, linewidth=1.8,
             label="累计占比")
    ax2.set_ylabel("累计占比 (%)")
    ax2.set_ylim(0, 105)
    ax2.axhline(80, color="#bbbbbb", linestyle="--", linewidth=1)
    ax2.spines["top"].set_visible(False)

    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=9, frameon=False)


def plot_keyword_bar(fig, rows, top_n=15, title="关键词综合得分"):
    """关键词得分横向条形图，颜色按得分深浅区分。"""
    fig.clear()
    ax = fig.add_subplot(111)
    if not rows:
        ax.axis("off")
        return

    data = rows[:top_n][::-1]
    words = [r["word"] for r in data]
    scores = [r["score"] for r in data]
    y = np.arange(len(data))
    colors = [PRIMARY if s >= max(scores) * 0.5 else SECONDARY for s in scores]
    ax.barh(y, scores, color=colors, height=0.65)
    ax.set_yticks(y)
    ax.set_yticklabels(words)
    ax.set_xlabel("综合得分")
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_discrimination(fig, positive, negative, title="关键词区分度（偏离全库平均水平）"):
    """双向条形图：正向为本文特征词，负向为本文偏弱的常用词。"""
    fig.clear()
    ax = fig.add_subplot(111)
    if not positive and not negative:
        ax.axis("off")
        return

    rows = list(reversed(negative)) + list(reversed(positive))
    words = [r[0] for r in rows]
    values = [r[1] for r in rows]
    y = np.arange(len(rows))
    colors = [ACCENT if v < 0 else PRIMARY for v in values]
    ax.barh(y, values, color=colors, height=0.65)
    ax.set_yticks(y)
    ax.set_yticklabels(words)
    ax.axvline(0, color="#888888", linewidth=1)
    ax.set_xlabel("权重偏离度")
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_heatmap(fig, matrix, labels, title="文档相似度矩阵"):
    """相似度热力图；文档数不多时在格子里标注数值。"""
    fig.clear()
    ax = fig.add_subplot(111)
    n = len(labels)
    if n == 0:
        ax.axis("off")
        return

    data = np.asarray(matrix, dtype=float)
    image = ax.imshow(data, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([_short(x) for x in labels], rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels([_short(x) for x in labels], fontsize=8)

    if n <= 12:
        for i in range(n):
            for j in range(n):
                value = data[i, j]
                color = "white" if value > 0.6 else "#333333"
                ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                        fontsize=7, color=color)

    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02, label="余弦相似度")


def plot_dendrogram(fig, merges, labels, title="文档层次聚类树状图"):
    """绘制平均链接聚类树状图（横向布局，文档名不会被裁切）。

    自行排版，不依赖 scipy：叶子在左侧按文档顺序排列，
    横轴为合并距离（1 - 余弦相似度），越靠右表示两簇差异越大。
    """
    fig.clear()
    ax = fig.add_subplot(111)
    n = len(labels)
    if n < 2 or not merges:
        ax.axis("off")
        ax.text(0.5, 0.5, "至少需要 2 篇文档才能聚类", ha="center", va="center",
                color="#999999")
        return

    lines = hierarchy.linkage_layout(merges, n)
    for x_left, y_left, x_right, y_right, y_parent, _l, _r in lines:
        # 原坐标中 x 为叶子位置、y 为合并高度；横向树状图把两者对调
        ax.plot([y_left, y_parent], [x_left, x_left], color=PRIMARY, linewidth=1.2)
        ax.plot([y_parent, y_parent], [x_left, x_right], color=PRIMARY, linewidth=1.2)
        ax.plot([y_parent, y_right], [x_right, x_right], color=PRIMARY, linewidth=1.2)

    ax.set_yticks(range(n))
    ax.set_yticklabels([_short(label, 12) for label in labels], fontsize=8)
    ax.invert_yaxis()                       # 第一篇文档排在最上方
    ax.set_xlabel("合并距离 (1 - 余弦相似度)")
    ax.set_title(title)
    ax.set_xlim(0, max(max(line[4] for line in lines) * 1.05, 0.1))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_ttr(fig, names, ttrs, token_counts, title="词汇丰富度 TTR"):
    """柱状图展示各文档 TTR，并在柱顶标注词量，避免误读短文本。"""
    fig.clear()
    ax = fig.add_subplot(111)
    if not names:
        ax.axis("off")
        return

    x = np.arange(len(names))
    ax.bar(x, ttrs, color=PRIMARY, width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([_short(n, 8) for n in names], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("TTR = 类符数 / 形符数")
    ax.set_title(title)
    _style(ax)
    for xi, value, count in zip(x, ttrs, token_counts):
        ax.text(xi, value, f"{value:.2f}\n({count}词)", ha="center", va="bottom", fontsize=7)


def plot_sentence_box(fig, names, sentence_lists, title="句长分布"):
    """箱线图：每篇文档的句子长度分布。"""
    fig.clear()
    ax = fig.add_subplot(111)
    data = [lst for lst in sentence_lists if lst]
    if not data:
        ax.axis("off")
        return

    labels = [_short(names[i], 8) for i, lst in enumerate(sentence_lists) if lst]
    box = ax.boxplot(data, patch_artist=True, widths=0.55)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    for patch in box["boxes"]:
        patch.set_facecolor(SECONDARY)
        patch.set_edgecolor(PRIMARY)
    for median in box["medians"]:
        median.set_color(ACCENT)
        median.set_linewidth(1.6)

    ax.set_ylabel("句子长度（字符）")
    ax.set_title(title)
    ax.tick_params(axis="x", labelsize=8, rotation=30)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_similarity_hist(fig, matrix, threshold=None, title="文档相似度分布"):
    """相似度分布直方图，配合阈值线观察"话题簇"是否明显。"""
    fig.clear()
    ax = fig.add_subplot(111)
    n = len(matrix)
    if n < 2:
        ax.axis("off")
        return

    values = [float(matrix[i, j]) for i in range(n) for j in range(i + 1, n)]
    ax.hist(values, bins=min(12, max(5, len(values))), color=SECONDARY,
            edgecolor="white")
    ax.set_xlabel("余弦相似度")
    ax.set_ylabel("文档对数")
    ax.set_title(title)
    _style(ax)
    threshold = config.SIM_THRESHOLD if threshold is None else threshold
    ax.axvline(threshold, color=ACCENT, linestyle="--", linewidth=1.4)
    ax.text(threshold, ax.get_ylim()[1] * 0.9, " 建图阈值",
            color=ACCENT, fontsize=9)


def render_wordcloud(fig, freq: dict, font_name: str = ""):
    """词云图；未安装 wordcloud 时给出提示而不是崩溃。"""
    fig.clear()
    ax = fig.add_subplot(111)
    try:
        from wordcloud import WordCloud
    except ImportError:
        ax.axis("off")
        ax.text(0.5, 0.5, "未安装 wordcloud，\n执行 pip install wordcloud 后可用",
                ha="center", va="center", color="#999999")
        return

    if not freq:
        ax.axis("off")
        return

    font_path = None
    if font_name:
        try:
            font_path = font_manager.findfont(font_manager.FontProperties(family=font_name))
        except Exception:
            font_path = None

    cloud = WordCloud(
        font_path=font_path,
        width=900, height=520,
        background_color="white",
        colormap="Blues",
        max_words=120,
        prefer_horizontal=0.9,
    ).generate_from_frequencies(freq)

    ax.imshow(cloud, interpolation="bilinear")
    ax.axis("off")


def new_figure(width=7.2, height=4.4) -> Figure:
    """创建统一尺寸的 Figure（使用 constrained 布局避免标签被裁）。"""
    return Figure(figsize=(width, height), dpi=100, layout="constrained")
