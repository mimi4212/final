# -*- coding: utf-8 -*-
"""统计指标模块。

对应报告第五章的五项指标（彼此维度不同，避免"换名字重复计数"）：
  M1 词汇丰富度   TTR = 类符数 / 形符数，并按文本长度分层对比
  M2 词频集中度   Top-K 累计占比 + 基尼系数
  M3 关键词区分度 词在本篇的 TF-IDF 权重与全库平均权重的偏离
  M4 相似结构    相似度矩阵 -> 阈值建图 -> 连通分量 / 图密度 / 聚类系数
  M5 结构特征    平均句长、长句占比、段落长度标准差
另提供 noise_ratio（见 preprocess）作为清洗效果的辅助指标。
"""

import re

import numpy as np

import config

# 句子切分：中文句末标点 + 换行
SENTENCE_SPLIT_RE = re.compile(r"[。！？!?；;\n]+")


def type_token_ratio(tokens) -> float:
    """词汇丰富度 TTR：不同词数 / 总词数。"""
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def top_k_ratio(tokens, k: int = 10) -> float:
    """Top-K 高频词的累计占比，反映用词是否集中。"""
    if not tokens:
        return 0.0
    counter = {}
    for word in tokens:
        counter[word] = counter.get(word, 0) + 1
    ordered = sorted(counter.values(), reverse=True)
    return sum(ordered[:k]) / len(tokens)


def gini(values) -> float:
    """基尼系数：0 表示完全均匀，越接近 1 表示词频分布越集中。"""
    array = np.sort(np.asarray(list(values), dtype=float))
    n = array.size
    if n == 0 or array.sum() == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float(2 * np.sum(index * array) / (n * array.sum()) - (n + 1) / n)


def keyword_discrimination(vector: np.ndarray, mean_vector: np.ndarray,
                           vocab, top_k: int = config.TOP_K_ECHO):
    """关键词区分度：本篇权重 - 全库平均权重。

    返回 (正向偏离最大的词, 负向偏离最大的词)，每项为 [(词, 偏离值), ...]。
    正向偏离说明该词是"本篇特征词"，负向偏离说明该词在全库更常见、本篇偏弱。
    """
    # 必须扫描全量词表：本篇未出现的词在向量中为 0，
    # 只有把这些维度纳入比较，才能得到真正的负向偏离。
    if len(vocab) == 0:
        return [], []
    deviations = [(vocab[i], float(vector[i] - mean_vector[i]))
                  for i in range(len(vocab))]
    deviations.sort(key=lambda item: -item[1])
    positive = deviations[:top_k]
    negative = deviations[-top_k:][::-1]
    return positive, negative


def structure_stats(text: str) -> dict:
    """文本结构特征：句长与段落长度。"""
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    lengths = [len(s) for s in sentences]
    paragraphs = [p for p in text.split("\n") if p.strip()]
    para_lengths = [len(p) for p in paragraphs]

    mean_len = float(np.mean(lengths)) if lengths else 0.0
    long_ratio = (sum(1 for n in lengths if n > config.LONG_SENTENCE_CHARS) / len(lengths)
                  if lengths else 0.0)
    para_std = float(np.std(para_lengths)) if para_lengths else 0.0

    return {
        "sentence_count": len(lengths),
        "sentence_lengths": lengths,
        "mean_sentence_len": mean_len,
        "long_sentence_ratio": long_ratio,
        "paragraph_count": len(para_lengths),
        "para_len_std": para_std,
    }


def _find(parent, x):
    """并查集查找（带路径压缩）。"""
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def graph_stats(matrix: np.ndarray, threshold: float = config.SIM_THRESHOLD) -> dict:
    """把相似度矩阵按阈值转成无向图，统计结构特征。

    - 连通分量数：文档聚成几个"话题簇"
    - 图密度：实际边数 / 可能边数
    - 平均聚类系数：局部抱团程度
    - 平均相似度：整体重复度
    """
    n = len(matrix)
    if n <= 1:
        return {"components": n, "edges": 0, "density": 0.0,
                "clustering": 0.0, "mean_similarity": 0.0, "threshold": threshold}

    mask = matrix >= threshold
    np.fill_diagonal(mask, False)

    parent = list(range(n))
    components = n
    for i in range(n):
        for j in range(i + 1, n):
            if mask[i, j]:
                root_i, root_j = _find(parent, i), _find(parent, j)
                if root_i != root_j:
                    parent[root_i] = root_j
                    components -= 1

    edges = int(mask.sum() // 2)
    density = edges / (n * (n - 1) / 2)

    # 平均聚类系数：C_i = 邻居间实际连边数 / 邻居间可能连边数
    coefficients = []
    for i in range(n):
        neighbors = np.nonzero(mask[i])[0]
        k = len(neighbors)
        if k < 2:
            coefficients.append(0.0)
            continue
        sub = mask[np.ix_(neighbors, neighbors)]
        links = sub.sum() / 2
        coefficients.append(float(links / (k * (k - 1) / 2)))

    iu = np.triu_indices(n, k=1)
    return {
        "components": components,
        "edges": edges,
        "density": float(density),
        "clustering": float(np.mean(coefficients)) if coefficients else 0.0,
        "mean_similarity": float(matrix[iu].mean()),
        "threshold": threshold,
    }


def build_doc_metrics(result) -> list:
    """汇总每篇文档的指标，供表格与图表使用。"""
    rows = []
    for i, name in enumerate(result.names):
        tokens = result.token_lists[i]
        text = result.clean_texts[i]
        structure = structure_stats(text)
        rows.append({
            "name": name,
            "chars": len(text),
            "tokens": len(tokens),
            "unique": len(set(tokens)),
            "ttr": type_token_ratio(tokens),
            "top10_ratio": top_k_ratio(tokens, 10),
            "gini": gini(result.freq[i].values()),
            "mean_sentence_len": structure["mean_sentence_len"],
            "long_sentence_ratio": structure["long_sentence_ratio"],
            "para_len_std": structure["para_len_std"],
            "sentence_lengths": structure["sentence_lengths"],
        })
    return rows
