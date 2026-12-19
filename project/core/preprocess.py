# -*- coding: utf-8 -*-
"""文本清洗模块。

流程：全半角归一 -> 去控制字符 -> 去 HTML 标签 -> 去 URL/邮箱
      -> 统一换行 -> 压缩空白 -> 去空行。
只做"字符级"清洗，不删除停用词；停用词在分词阶段过滤，
这样界面上的"清洗前后对比"看到的仍是可读的完整文本。
"""

import re
import unicodedata

# 各类噪声的匹配式，统一放在模块顶部便于维护
URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
HTML_RE = re.compile(r"<[^<>]{1,200}>")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
SPACE_RE = re.compile(r"[ \t\u00a0\u3000]+")
MULTI_NEWLINE_RE = re.compile(r"\n{2,}")


def to_halfwidth(text: str) -> str:
    """全角转半角，并把兼容字符（如 ①②）归一为标准形式。"""
    return unicodedata.normalize("NFKC", text)


def clean_text(raw: str) -> str:
    """执行清洗，返回清洗后的文本。

    空输入返回空串，不抛异常，便于界面上批量处理。
    """
    if not raw:
        return ""
    text = to_halfwidth(raw)
    text = CTRL_RE.sub("", text)          # 去掉不可见控制字符
    text = HTML_RE.sub(" ", text)         # 去掉网页标签
    text = URL_RE.sub(" ", text)          # 去掉链接
    text = EMAIL_RE.sub(" ", text)        # 去掉邮箱
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = SPACE_RE.sub(" ", text)        # 连续空格/制表符压缩为一个空格
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = MULTI_NEWLINE_RE.sub("\n", text)   # 多个空行压缩为一个
    return text.strip()


def noise_ratio(raw: str) -> float:
    """噪声度：标点、数字、空白字符占总字符的比例。

    作为文本清洗效果的辅助指标（不计入五项主指标）。
    """
    if not raw:
        return 0.0
    noise = sum(
        1 for ch in raw
        if ch.isspace() or ch.isdigit() or unicodedata.category(ch).startswith("P")
    )
    return noise / len(raw)


def clean_stats(raw: str, cleaned: str) -> dict:
    """返回清洗前后的对比统计，供界面显示。"""
    raw_len, clean_len = len(raw), len(cleaned)
    return {
        "raw_chars": raw_len,
        "clean_chars": clean_len,
        "removed_chars": max(raw_len - clean_len, 0),
        "removed_ratio": (raw_len - clean_len) / raw_len if raw_len else 0.0,
        "noise_ratio": noise_ratio(raw),
    }
