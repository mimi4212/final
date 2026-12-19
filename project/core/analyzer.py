# -*- coding: utf-8 -*-
"""词频与关键词分析模块（全部自行实现，不调用现成的 TF-IDF / 关键词接口）。

核心公式：
  1) TF-IDF 权重： w(t,d) = (1 + log tf) * (log((N+1)/(df+1)) + 1)
  2) 位置加权：   S(t,d) = w(t,d) * (1 + alpha * p_t) * beta_t
     其中 p_t 为词语首次出现的相对位置（0 表示文首，1 表示文末），
     beta_t 为区段系数（标题区 1.5 / 首段 1.2 / 正文 1.0）。
"""

import math
from collections import Counter

import config


def word_frequency(tokens) -> Counter:
    """统计词频，返回 Counter（词 -> 次数）。"""
    return Counter(tokens)


def document_frequency(token_lists) -> Counter:
    """统计文档频率 df：某个词出现在多少篇文档中（同一篇只计一次）。"""
    df = Counter()
    for tokens in token_lists:
        df.update(set(tokens))
    return df


def compute_idf(token_lists):
    """计算 IDF 表。

    采用平滑形式 idf = log((N+1)/(df+1)) + 1，保证 idf >= 1，
    避免高频词权重被压到 0，同时避免 df=0 时除零。
    """
    n_docs = len(token_lists)
    df = document_frequency(token_lists)
    idf = {word: math.log((n_docs + 1) / (count + 1)) + 1.0
           for word, count in df.items()}
    return idf, n_docs


def tf_weight(tf: int) -> float:
    """次线性词频：1 + log(tf)，抑制超高频词对权重的支配。"""
    return 1.0 + math.log(tf) if tf > 0 else 0.0


def tfidf_weight(tf: int, idf: float) -> float:
    """单个词在单篇文档中的 TF-IDF 权重。"""
    return tf_weight(tf) * idf


def segment_beta(position: float,
                 head_ratio: float = config.POSITION_HEAD_RATIO,
                 body_ratio: float = config.POSITION_BODY_RATIO,
                 beta_title: float = config.BETA_TITLE,
                 beta_head: float = config.BETA_HEAD) -> float:
    """按词语首次出现的相对位置返回区段系数 beta。"""
    if position < head_ratio:
        return beta_title
    if position < body_ratio:
        return beta_head
    return 1.0


def keyword_scores(tokens, idf, top_n: int = config.KEYWORD_N,
                   alpha: float = config.POSITION_ALPHA) -> list:
    """对单篇文档的关键词进行综合打分并排序。

    返回列表，每项为字典：
      word / freq / first_pos / tfidf / pos_factor / beta / score / rank
    """
    if not tokens:
        return []

    total = len(tokens)
    counts = word_frequency(tokens)

    # 记录每个词首次出现的位置（相对位置，0~1）
    first_pos = {}
    for index, word in enumerate(tokens):
        if word not in first_pos:
            first_pos[word] = index / total

    rows = []
    for word, freq in counts.items():
        position = first_pos[word]
        beta = segment_beta(position)
        base = tfidf_weight(freq, idf.get(word, 1.0))
        pos_factor = 1.0 + alpha * position
        rows.append({
            "word": word,
            "freq": freq,
            "first_pos": position,
            "tfidf": base,
            "pos_factor": pos_factor,
            "beta": beta,
            "score": base * pos_factor * beta,
        })

    # 分数降序；分数相同按词频、词形排，保证结果稳定可复现
    rows.sort(key=lambda r: (-r["score"], -r["freq"], r["word"]))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank

    return rows[:top_n] if top_n else rows


def corpus_top_words(token_lists, top_n: int = config.TOP_N) -> list:
    """全语料汇总词频 Top-N，返回 [(词, 次数), ...]。"""
    counter = Counter()
    for tokens in token_lists:
        counter.update(tokens)
    return counter.most_common(top_n)
