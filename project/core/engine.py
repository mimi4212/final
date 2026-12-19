# -*- coding: utf-8 -*-
"""分析流水线：把各算法模块串成一次完整分析。

界面层只需构造 documents 与 params，调用 analyze() 即可拿到结果对象，
计算过程支持 progress 回调，便于在 QThread 中更新进度条。
"""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

import config
from core import analyzer, hierarchy, metrics, preprocess, similarity, tokenizer


@dataclass
class AnalysisResult:
    """一次分析的全部产物，界面各标签页共享该对象。"""
    names: list = field(default_factory=list)
    raw_texts: list = field(default_factory=list)
    clean_texts: list = field(default_factory=list)
    token_lists: list = field(default_factory=list)
    idf: dict = field(default_factory=dict)
    vocab: list = field(default_factory=list)
    freq: list = field(default_factory=list)
    keywords: list = field(default_factory=list)
    vectors: np.ndarray = None
    mean_vector: np.ndarray = None
    sim_matrix: np.ndarray = None
    doc_metrics: list = field(default_factory=list)
    graph: dict = field(default_factory=dict)
    corpus: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    merges: list = field(default_factory=list)

    @property
    def doc_count(self) -> int:
        return len(self.names)


def default_params() -> dict:
    """默认参数，界面右侧面板可覆盖。"""
    return {
        "top_n": config.TOP_N,
        "keyword_n": config.KEYWORD_N,
        "alpha": config.POSITION_ALPHA,
        "threshold": config.SIM_THRESHOLD,
        "stopword_path": str(config.STOPWORD_PATH),
    }


def analyze(documents, params=None, progress=None) -> AnalysisResult:
    """执行完整分析。

    documents: [{"name": str, "raw": str}, ...]
    progress: 可选回调 progress(percent:int, message:str)
    """
    params = params or default_params()
    result = AnalysisResult(params=params)

    if not documents:
        raise ValueError("没有可分析的文档，请先导入文本。")

    def report(percent, message):
        if progress:
            progress(int(percent), message)

    report(2, "读取停用词表")
    stopwords = tokenizer.load_stopwords(params.get("stopword_path"))

    # ---------------- 1. 清洗 ----------------
    total = len(documents)
    for i, doc in enumerate(documents):
        raw = doc.get("raw", "")
        clean = preprocess.clean_text(raw)
        result.names.append(doc.get("name") or f"文档{i + 1}")
        result.raw_texts.append(raw)
        result.clean_texts.append(clean)
        report(5 + int(15 * (i + 1) / total), f"清洗文本：{result.names[-1]}")

    # ---------------- 2. 分词 ----------------
    for i, clean in enumerate(result.clean_texts):
        result.token_lists.append(tokenizer.tokenize(clean, stopwords))
        report(20 + int(20 * (i + 1) / total), f"分词：{result.names[i]}")

    if all(len(tokens) == 0 for tokens in result.token_lists):
        raise ValueError("分词结果为空，请检查文本内容或停用词表。")

    # ---------------- 3. 词频与 IDF ----------------
    report(45, "统计词频与 IDF")
    result.idf, n_docs = analyzer.compute_idf(result.token_lists)
    result.freq = [analyzer.word_frequency(tokens) for tokens in result.token_lists]

    # ---------------- 4. 关键词打分 ----------------
    report(55, "计算关键词得分")
    for tokens in result.token_lists:
        result.keywords.append(analyzer.keyword_scores(
            tokens, result.idf,
            top_n=params.get("keyword_n", config.KEYWORD_N),
            alpha=params.get("alpha", config.POSITION_ALPHA),
        ))

    # ---------------- 5. 向量化与相似度 ----------------
    report(68, "构造文本向量并计算相似度")
    matrix, vectors, vocab = similarity.similarity_matrix(result.token_lists, result.idf)
    result.sim_matrix = matrix
    result.vectors = np.vstack(vectors) if vectors else np.zeros((0, len(vocab)), dtype=np.float32)
    result.vocab = vocab
    result.mean_vector = (result.vectors.mean(axis=0) if len(vectors)
                          else np.zeros(len(vocab), dtype=np.float32))

    # ---------------- 6. 统计指标 ----------------
    report(82, "计算五项统计指标")
    result.doc_metrics = metrics.build_doc_metrics(result)
    result.graph = metrics.graph_stats(matrix, params.get("threshold", config.SIM_THRESHOLD))

    all_tokens = [word for tokens in result.token_lists for word in tokens]
    counter_all = Counter(all_tokens)
    result.corpus = {
        "doc_count": n_docs,
        "vocab_size": len(vocab),
        "total_tokens": len(all_tokens),
        "top_words": analyzer.corpus_top_words(result.token_lists, params.get("top_n", config.TOP_N)),
        "mean_doc_len": float(np.mean([len(t) for t in result.token_lists])) if n_docs else 0.0,
        "top10_ratio": metrics.top_k_ratio(all_tokens, 10),
        "gini": metrics.gini(counter_all.values()),
        "ttr": metrics.type_token_ratio(all_tokens),
    }

    # ---------------- 7. 层次聚类（供树状图） ----------------
    report(92, "执行层次聚类")
    if result.doc_count >= 2:
        distance = hierarchy.distance_from_similarity(matrix)
        result.merges = hierarchy.average_linkage(distance)

    report(100, "分析完成")
    return result


def document_table(result: AnalysisResult) -> list:
    """整理成表格行，供导出与界面展示。"""
    rows = []
    for i, item in enumerate(result.doc_metrics):
        keywords = "、".join(k["word"] for k in result.keywords[i][:8])
        rows.append({
            "name": item["name"],
            "chars": item["chars"],
            "tokens": item["tokens"],
            "unique": item["unique"],
            "ttr": round(item["ttr"], 4),
            "top10_ratio": round(item["top10_ratio"], 4),
            "gini": round(item["gini"], 4),
            "mean_sentence_len": round(item["mean_sentence_len"], 2),
            "long_sentence_ratio": round(item["long_sentence_ratio"], 4),
            "keywords": keywords,
        })
    return rows


def corpus_counter(result: AnalysisResult) -> Counter:
    """全语料词频计数器。"""
    counter = Counter()
    for tokens in result.token_lists:
        counter.update(tokens)
    return counter
