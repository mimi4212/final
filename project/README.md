# 文本智能处理与分析工具（选题 8）

《面向数据科学的编程语言 Python》大作业项目骨架。
PyQt5 图形界面 + SQLite 持久化，词频统计、TF-IDF、关键词打分、
文本向量、余弦相似度全部**自行实现**，未调用 sklearn / jieba.analyse 等封装接口
（jieba 仅用于分词）。

---

## 一、快速运行

**环境要求**：Python 3.9 及以上（本项目在 3.12 上调试通过），Windows / macOS / Linux 均可。

```bash
# 1. 安装依赖（国内网络建议加镜像源）
pip install -r requirements.txt
# pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 启动程序
python main.py
```

首次启动会自动载入 `data/samples` 下的 5 篇示例文档，
直接点右侧蓝色按钮 **「开始分析」** 就能看到全部功能。

其他命令：

```bash
python scripts/selftest.py     # 命令行自测：不启动界面，跑通算法并生成 8 张图表
python scripts/screenshot.py   # 离屏渲染界面截图（用于报告第四章）
```

> 若 `pip install PyQt5` 失败，先确认 Python 版本在 3.9–3.12 之间，再换清华源重试。

---

## 二、功能与任务书对照

| 任务书要求 | 实现位置 | 说明 |
|---|---|---|
| 文本导入：TXT / CSV / 粘贴 / 多篇 / 异常提示 | `core/io_utils.py`、左栏按钮 | 多编码候选严格解码，按分词可读性评分择优，chardet 兜底 |
| 文本清洗：去特殊符号、多余空格、自定义停用词、前后对比 | `core/preprocess.py`、标签页 1 | 左右双栏对照，并显示去除字数与噪声度 |
| 词频统计：自主实现 | `core/analyzer.word_frequency`、标签页 2 | 全语料汇总 / 单篇切换，表格 + 柱状图 |
| 关键词提取：综合打分、不只靠词频、数量可调、说明思路 | `core/analyzer.keyword_scores`、标签页 3 | 词频 × TF-IDF × 位置加权 × 区段系数，中间量全部落表 |
| 文本相似度：自主构造向量与余弦 | `core/similarity.py`、标签页 4 | 词表映射 → TF-IDF 稠密向量 → L2 归一化 → 点积 |
| 五项统计指标 + 图表 | `core/metrics.py`、标签页 5 | 见第五节，五个维度互不重复 |
| 结果可视化：词云、高频词柱状图等 | `core/charts.py` | 8 类图：柱状、帕累托、热力图、树状图、箱线图、直方图、词云 |
| 结果导出 + 持久化 | 标签页 6、`core/storage.py` | CSV 全部 UTF-8-SIG，Excel 直接打开不乱码 |
| GUI 界面 | `ui/main_window.py` | 三栏布局 + 六个标签页，计算放 QThread 不卡界面 |
| 模块化设计 | `core/` 与 `ui/` 分层 | 算法与界面完全解耦，`scripts/selftest.py` 可脱离界面运行 |

---

## 三、目录结构

```
Python大作业_文本智能处理工具/
├── main.py                  # 程序入口
├── config.py                # 路径、算法参数、中文字体候选
├── requirements.txt
├── README.md
├── core/                    # 算法层（不依赖 Qt）
│   ├── io_utils.py          # 文件导入、编码兜底、CSV 文本列识别
│   ├── preprocess.py        # 文本清洗、噪声度
│   ├── tokenizer.py         # jieba 分词 + 停用词过滤
│   ├── analyzer.py          # 词频、IDF、TF-IDF、关键词打分
│   ├── similarity.py        # 词表、向量化、余弦相似度
│   ├── metrics.py           # 五项统计指标、相似度建图
│   ├── hierarchy.py         # 平均链接层次聚类（自实现）
│   ├── charts.py            # matplotlib 绘图封装
│   ├── engine.py            # 分析流水线
│   └── storage.py           # SQLite 持久化
├── ui/
│   ├── main_window.py       # 主窗口与全部交互
│   ├── canvas.py            # matplotlib 画布封装
│   └── workers.py           # QThread 后台计算
├── data/
│   ├── stopwords.txt        # 停用词表
│   ├── samples/             # 5 篇示例文档
│   └── app.db               # 运行后自动生成
├── scripts/
│   ├── selftest.py          # 命令行自测 + 批量出图
│   └── screenshot.py        # 离屏界面截图
└── exports/                 # 导出结果与自测图表
```

---

## 四、核心算法

**1) TF-IDF 权重（次线性词频 + 平滑 IDF）**

\[
w_{t,d} = \left(1+\log tf_{t,d}\right)\cdot\left(\log\frac{N+1}{df_t+1}+1\right)
\]

`1+log(tf)` 抑制超高频词，`+1` 保证 IDF 不为负，`df` 按"出现该词的文档数"统计
（同一篇只计一次）。

**2) 关键词综合打分（词频 + 位置 + 区段）**

\[
S_t = w_{t,d}\cdot\left(1+\alpha p_t\right)\cdot \beta_t
\]

- \(p_t\)：词语首次出现的相对位置，0 为文首、1 为文末；
- \(\alpha\)：位置权重系数，界面可调（默认 0.6）；
- \(\beta_t\)：区段系数，前 15% 记 1.5（标题/导语）、前 35% 记 1.2（首段）、其余 1.0。

这样"出现在开头的词"会比"只在文末出现一次的词"得分更高，符合题面
"不只单纯依靠词频"的要求。

**3) 文本向量与余弦相似度**

用全语料词表建立 `词 → 下标` 映射，每篇文档按 TF-IDF 权重填成稠密向量，
再做 L2 归一化：

\[
\cos(\vec a,\vec b)=\frac{\sum_t a_t b_t}{\sqrt{\sum_t a_t^2}\sqrt{\sum_t b_t^2}}
\]

归一化后余弦等价于点积，矩阵计算量从 \(O(n^2V)\) 降为一次矩阵乘法级别。

**4) 层次聚类（自实现，不依赖 scipy）**

平均链接法：初始每篇一簇，每轮合并距离最近的两簇，
新簇到其他簇的距离按成员数加权平均，得到树状图合并序列。

---

## 五、五项统计指标

| 编号 | 指标 | 计算方式 | 图表 |
|---|---|---|---|
| M1 | 词汇丰富度 TTR | 类符数 / 形符数，柱顶标注词量避免短文本误读 | 柱状图 |
| M2 | 词频集中度 | Top-10 累计占比 + 基尼系数（词频分布不均程度） | 帕累托图 |
| M3 | 关键词区分度 | 本篇 TF-IDF 权重 − 全库平均权重，正负偏离分别展示 | 双向条形图 |
| M4 | 相似度结构 | 相似度矩阵按阈值建图：连通分量、边数、图密度、平均聚类系数 | 分布直方图 |
| M5 | 文本结构特征 | 平均句长、长句（>40 字）占比、段落长度标准差 | 箱线图 |

辅助指标：**噪声度**（标点/数字/空白占比），显示在"文档与清洗"页，不计入五项。

---

## 六、数据库设计（SQLite）

| 表 | 主键 | 作用 |
|---|---|---|
| `documents` | id | 文档原文、清洗文本、字数、来源 |
| `word_freq` | (doc_id, word) | 词频与 TF-IDF 明细 |
| `keywords` | (doc_id, rank) | 关键词得分及全部中间量 |
| `similarity` | (doc_a, doc_b) | 文档两两余弦相似度 |
| `stopwords` | word | 停用词表 |
| `analysis_runs` | id | 每次分析的参数快照，便于复现实验 |

外键均带 `ON DELETE CASCADE`，删除文档时自动清理从表数据。

---

## 七、常见问题

**图表中文显示为方块**
程序会按 `config.CJK_FONT_CANDIDATES` 顺序探测字体，Windows 一般命中"Microsoft YaHei"。
Linux 若缺失，安装 `fonts-noto-cjk` 或把可用字体名加到该列表首位。

**报错 `No module named PyQt5`**
依赖没装到当前解释器。用 `python -m pip install -r requirements.txt`，并确认
`python -c "import PyQt5"` 不报错。

**CSV 导入后变成很多篇文档**
这是刻意设计：`config.CSV_ONE_DOC_PER_ROW = True` 时每行一篇，适合语料库；
想整份文件当一篇，改成 `False`。

**词云页空白**
未安装 `wordcloud` 时会显示提示文字，安装后重启即可。

**相似度普遍很低（0.0x）**
短文本的 TF-IDF 余弦本身偏低，属正常现象。示例数据中同主题文档约 0.15、
跨主题约 0.02。默认建图阈值已降到 0.10，可在右侧面板调整。

---

## 八、可继续扩展（答辩加分点）

1. 情感倾向分析：自建正负情感词典，统计情感词密度；
2. 关键词共现网络：用共现矩阵画社会网络图，识别主题簇；
3. 增量索引：把词表与 IDF 落库，支持新文档增量更新；
4. 报告自动生成：把分析结果按模板导出 Word（python-docx）；
5. 大文件优化：倒排索引 + 稀疏矩阵（scipy.sparse）替代稠密向量。

---

> 提交前请把文件夹与报告改名为「面向数据科学的编程语言Python_学号_姓名」，
> 源码压缩后与报告放在同一文件夹内。
