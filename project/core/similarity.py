# -*- coding: utf-8 -*-
"""文本向量化与相似度计算模块（自行实现，不调用现成相似度接口）。

步骤：
  1) 用全语料的词表建立"词 -> 维度下标"的映射；
  2) 每篇文档按其 TF-IDF 权重填成稠密向量；
  3) 做 L2 归一化，使余弦相似度退化为点积，便于批量计算。
"""

from collections import Counter

import numpy as np

from core.analyzer import tfidf_weight


def build_vocabulary(token_lists):
    """构建全语料词表。

    返回 (index, vocab)：index 为 词->下标 字典，vocab 为按下标排列的词列表。
    """
    vocab = sorted({word for tokens in token_lists for word in tokens})
    return {word: i for i, word in enumerate(vocab)}, vocab


def to_vector(tokens, index, idf) -> np.ndarray:
    """把一篇文档转成 L2 归一化后的 TF-IDF 向量。"""
    vector = np.zeros(len(index), dtype=np.float32)
    for word, freq in Counter(tokens).items():
        position = index.get(word)
        if position is None:
            continue
        vector[position] = tfidf_weight(freq, idf.get(word, 1.0))
    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector /= norm
    return vector


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """余弦相似度；任一向量为零向量时返回 0。"""
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0:
        return 0.0
    return float(np.dot(a, b) / denominator)


def similarity_matrix(token_lists, idf):
    """计算文档两两之间的余弦相似度矩阵，对角线为 1。"""
    index, vocab = build_vocabulary(token_lists)
    vectors = [to_vector(tokens, index, idf) for tokens in token_lists]
    n = len(vectors)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32), vectors, vocab
    # to_vector 已完成 L2 归一化，余弦相似度等价于点积，一次矩阵乘法即可
    stacked = np.vstack(vectors)
    matrix = np.clip((stacked @ stacked.T).astype(np.float32), -1.0, 1.0)
    np.fill_diagonal(matrix, 1.0)
    return matrix, vectors, vocab


def similarity_pairs(matrix, names, threshold: float = 0.0) -> list:
    """把相似度矩阵展开成 (文档A, 文档B, 相似度) 的明细列表，按相似度降序。"""
    rows = []
    n = len(names)
    for i in range(n):
        for j in range(i + 1, n):
            score = float(matrix[i, j])
            if score >= threshold:
                rows.append({"a": names[i], "b": names[j], "score": score})
    rows.sort(key=lambda r: -r["score"])
    return rows
