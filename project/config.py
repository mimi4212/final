# -*- coding: utf-8 -*-
"""全局配置模块。

集中存放路径常量与算法参数，避免在业务代码里出现魔法数字，
也方便报告中"参数设置"一节直接引用。
"""

from pathlib import Path

# ---------------------------------------------------------------- 路径
BASE_DIR = Path(__file__).resolve().parent          # 项目根目录
DATA_DIR = BASE_DIR / "data"                        # 数据目录
SAMPLE_DIR = DATA_DIR / "samples"                   # 示例文档
EXPORT_DIR = BASE_DIR / "exports"                   # 结果导出目录
DB_PATH = DATA_DIR / "app.db"                       # SQLite 数据库文件
STOPWORD_PATH = DATA_DIR / "stopwords.txt"          # 默认停用词表
USER_DICT_PATH = DATA_DIR / "userdict.txt"          # 用户自定义词典（可选）
LOG_PATH = BASE_DIR / "run.log"                     # 运行日志

# ---------------------------------------------------------------- 分词参数
MIN_TOKEN_LEN = 2              # 中文词语的最小长度（单字噪声多）
TOP_N = 20                     # 词频图表默认展示词数

# ---------------------------------------------------------------- 关键词打分参数
KEYWORD_N = 15                 # 默认提取关键词数量
POSITION_ALPHA = 0.6           # 位置权重系数 α：S = w * (1 + αp) * β
BETA_TITLE = 1.5               # 标题/首句区段系数
BETA_HEAD = 1.2                # 首段区段系数
POSITION_HEAD_RATIO = 0.15     # 文本前 15% 视为标题/导语区
POSITION_BODY_RATIO = 0.35     # 文本前 35% 视为首段区

# ---------------------------------------------------------------- 相似度参数
SIM_THRESHOLD = 0.10           # 相似度建图阈值（短文本余弦值普遍偏低，不宜设高）
TOP_K_ECHO = 10                # 关键词区分度展示条数

# ---------------------------------------------------------------- 结构统计参数
LONG_SENTENCE_CHARS = 40       # 长句判定阈值（字符数）

# ---------------------------------------------------------------- 导入参数
CSV_ONE_DOC_PER_ROW = True     # True：CSV 每行作为一篇文档；False：整个文件一篇
CSV_MAX_ROWS = 500             # 单次导入的行数上限，防止误导入超大表格
ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "gbk", "big5")   # 编码兜底顺序

# ---------------------------------------------------------------- 绘图字体
# 按优先级探测，第一个命中的用于 matplotlib / wordcloud
CJK_FONT_CANDIDATES = [
    "Microsoft YaHei",     # Windows 微软雅黑
    "SimHei",              # Windows 黑体
    "SimSun",              # Windows 宋体
    "Noto Sans CJK SC",    # Linux
    "Source Han Sans SC",  # 思源黑体
    "WenQuanYi Zen Hei",   # Linux 文泉驿
    "PingFang SC",         # macOS
    "Heiti SC",            # macOS
    "Arial Unicode MS",
]
