# -*- coding: utf-8 -*-
"""命令行自测脚本（不启动界面）。

用途：
  1) 验证核心算法可独立运行（对应报告 5.1 的功能测试）；
  2) 批量生成报告所需的图表，输出到 exports/selftest/；
  3) 现场演示前快速检查数据是否正常。

运行：python scripts/selftest.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")                       # 无界面环境下渲染

from core import charts, engine, io_utils      # noqa: E402
from core.charts import new_figure             # noqa: E402


def main():
    documents = io_utils.load_sample_documents()
    if not documents:
        print("未找到示例文档，请检查 data/samples 目录")
        return 1

    print(f"载入示例文档 {len(documents)} 篇：")
    for doc in documents:
        print(f"  - {doc['name']}（{len(doc['raw'])} 字）")

    result = engine.analyze(documents)
    print("\n=========== 分析结果 ===========")
    print(f"文档数：{result.doc_count}")
    print(f"词表规模：{len(result.vocab)}")
    print(f"总词数：{result.corpus['total_tokens']}")
    print(f"全语料 TTR：{result.corpus['ttr']:.4f}")
    print(f"Top10 词占比：{result.corpus['top10_ratio']:.2%}")
    print(f"词频基尼系数：{result.corpus['gini']:.4f}")
    print(f"平均相似度：{result.graph['mean_similarity']:.4f}")
    print(f"连通分量：{result.graph['components']}｜图密度：{result.graph['density']:.4f}")

    print("\n各文档关键词（前 5）：")
    for i, name in enumerate(result.names):
        words = "、".join(f"{k['word']}({k['score']:.2f})" for k in result.keywords[i][:5])
        print(f"  {name}: {words}")

    out_dir = ROOT / "exports" / "selftest"
    out_dir.mkdir(parents=True, exist_ok=True)
    charts.configure_fonts()

    counter = engine.corpus_counter(result)
    top = counter.most_common(15)

    jobs = [
        ("01_词频Top15.png", lambda fig: charts.plot_top_words(
            fig, [w for w, _ in top], [c for _, c in top])),
        ("02_词频帕累托.png", lambda fig: charts.plot_pareto(
            fig, [w for w, _ in top], [c for _, c in top])),
        ("03_关键词得分.png", lambda fig: charts.plot_keyword_bar(
            fig, result.keywords[0])),
        ("04_相似度热力图.png", lambda fig: charts.plot_heatmap(
            fig, result.sim_matrix, result.names)),
        ("05_层次聚类树状图.png", lambda fig: charts.plot_dendrogram(
            fig, result.merges, result.names)),
        ("06_词汇丰富度.png", lambda fig: charts.plot_ttr(
            fig, result.names,
            [m["ttr"] for m in result.doc_metrics],
            [m["tokens"] for m in result.doc_metrics])),
        ("07_句长分布.png", lambda fig: charts.plot_sentence_box(
            fig, result.names, [m["sentence_lengths"] for m in result.doc_metrics])),
        ("08_相似度分布.png", lambda fig: charts.plot_similarity_hist(
            fig, result.sim_matrix)),
    ]

    for filename, draw in jobs:
        fig = new_figure(8, 4.8)
        draw(fig)
        path = out_dir / filename
        fig.savefig(path, dpi=160)
        print(f"已生成图表：{path}")

    print("\n自测通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
