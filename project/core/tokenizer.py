# -*- coding: utf-8 -*-
"""中文分词模块。

仅使用 jieba 完成"分词"这一步（题目允许），
后续的词频统计、关键词打分、向量构造全部自行实现。
"""

import logging
import re

import jieba

import config

# 纯符号/空白：re.UNICODE 下 \W 只在中文等字母数字之外匹配
PUNCT_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
ASCII_WORD_RE = re.compile(r"^[a-zA-Z][a-zA-Z\-']+$")

_jieba_ready = False


def init_jieba(user_dict=None):
    """初始化分词器：关闭嘈杂日志，按需加载自定义词典。"""
    global _jieba_ready
    if _jieba_ready:
        return
    jieba.setLogLevel(logging.WARNING)      # 屏蔽 jieba 的构建缓存日志
    if user_dict is not None and user_dict.exists():
        try:
            jieba.load_userdict(str(user_dict))
        except Exception:
            pass                            # 词典损坏不影响主流程
    _jieba_ready = True


def load_stopwords(path) -> set:
    """读取停用词表，一行一个词；# 开头视为注释。"""
    words = set()
    if path is None:
        return words
    try:
        for line in open(path, "r", encoding="utf-8", errors="ignore"):
            word = line.strip()
            if word and not word.startswith("#"):
                words.add(word)
    except FileNotFoundError:
        pass
    return words


def tokenize(text: str, stopwords=None) -> list:
    """把文本切成有效词列表。

    过滤规则：
      1) 纯标点、纯数字、空白 -> 丢弃
      2) 含中文的词，长度需 >= MIN_TOKEN_LEN（单字多为虚词/噪声）
      3) 英文词统一转小写，长度需 >= 2
      4) 命中停用词表 -> 丢弃
    """
    init_jieba(config.USER_DICT_PATH)
    stopwords = stopwords or set()
    tokens = []

    for word in jieba.lcut(text):
        word = word.strip()
        if not word:
            continue
        if PUNCT_ONLY_RE.match(word):        # 标点、空白、纯符号
            continue
        if word.isdigit():                   # 纯数字
            continue

        if CJK_RE.search(word):
            if len(word) < config.MIN_TOKEN_LEN:
                continue
        elif ASCII_WORD_RE.match(word):
            word = word.lower()
            if len(word) < config.MIN_TOKEN_LEN:
                continue
        else:
            continue

        if word in stopwords:
            continue
        tokens.append(word)

    return tokens
