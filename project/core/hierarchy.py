# -*- coding: utf-8 -*-
"""层次聚类（平均链接法）与树状图数据生成。

不依赖 scipy，自行实现凝聚式聚类：
  1) 初始每个文档自成一簇；
  2) 每轮合并距离最近的两簇；
  3) 新簇到其他簇的距离取"按簇大小加权平均"（average linkage）。
复杂度 O(n^3)，课程作业的文档规模（几十篇）完全够用。
"""

import numpy as np


def average_linkage(distance: np.ndarray) -> list:
    """对距离矩阵执行平均链接聚类。

    返回合并记录列表，每项为 (左子簇, 右子簇, 合并高度, 新簇编号, 簇内下标列表)。
    """
    n = len(distance)
    if n < 2:
        return []

    # 预分配 2n-1 的方阵：合并过程会产生编号 n..2n-2 的新簇
    size = max(2 * n - 1, 1)
    dist = np.full((size, size), np.inf, dtype=float)
    dist[:n, :n] = np.asarray(distance, dtype=float)
    np.fill_diagonal(dist, np.inf)

    active = list(range(n))
    members = {i: [i] for i in range(n)}
    sizes = {i: 1 for i in range(n)}
    merges = []
    next_id = n

    while len(active) > 1:
        # 找出当前最近的一对簇（簇数量小，直接双重循环）
        best = (np.inf, -1, -1)
        for a in range(len(active)):
            for b in range(a + 1, len(active)):
                i, j = active[a], active[b]
                if dist[i, j] < best[0]:
                    best = (dist[i, j], i, j)
        height, i, j = best

        new_id = next_id
        next_id += 1
        merges.append((i, j, float(height), new_id, members[i] + members[j]))

        members[new_id] = members[i] + members[j]
        sizes[new_id] = sizes[i] + sizes[j]

        # 平均链接：新簇与其他簇的距离按成员数加权
        for k in active:
            if k in (i, j):
                continue
            new_dist = (dist[i, k] * sizes[i] + dist[j, k] * sizes[j]) / sizes[new_id]
            dist[new_id, k] = dist[k, new_id] = new_dist

        # 被合并的簇退出，新簇加入
        active = [k for k in active if k not in (i, j)] + [new_id]

    return merges


def linkage_layout(merges: list, n_leaves: int) -> list:
    """计算树状图坐标。

    返回 [(x_left, y_left, x_right, y_right, y_parent, 左簇, 右簇), ...]，
    其中叶子节点 y = 0，x 取其文档下标。
    """
    coords = {i: (float(i), 0.0) for i in range(n_leaves)}
    lines = []
    for left, right, height, new_id, _members in merges:
        x_left, y_left = coords[left]
        x_right, y_right = coords[right]
        lines.append((x_left, y_left, x_right, y_right, height, left, right))
        coords[new_id] = ((x_left + x_right) / 2.0, height)
    return lines


def distance_from_similarity(matrix: np.ndarray) -> np.ndarray:
    """余弦相似度转距离：d = 1 - cos，取值范围 0~2。"""
    return 1.0 - np.asarray(matrix, dtype=float)
