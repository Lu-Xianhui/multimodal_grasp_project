#!/usr/bin/env python3
"""
统一的几何启发式热力图生成模块 (v1)

合并 evaluate_full.py、run_ycb_video_pipeline.py、affordance_predictor.py
三处的 _heuristic_heatmap / _mock_predict / 内联启发式实现，
确保所有模块使用一致的权重和逻辑。

P0-F3 修复: 移除所有随机噪声 (确定性输出)。

用法:
    from data_utils.heuristic_heatmap import compute_heuristic_heatmap
    hm = compute_heuristic_heatmap(point_cloud, method="default")
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import KDTree


def compute_heuristic_heatmap(
    point_cloud: np.ndarray,
    method: str = "default",
    seed: int = 42,
) -> np.ndarray:
    """生成基于点云几何特征的启发式热力图 (确定性, 无随机噪声).

    这是当 GREAT 模型不可用时的学术诚实回退方案。
    热力图基于以下几何特征:
      1. 表面法线垂直度 (normal_upward): 越接近水平面越适合从上方抓取
      2. Z 轴高度 (z_score): 中上部位置最佳
      3. XY 平面中心距 (center_score): 靠近质心更稳定

    Args:
        point_cloud: (N, 3) 点云坐标, 形状 (N, 3)
        method: 策略 — "default" (推荐) 统一权重,
                 "simple" 简化版 (高度+中心+边缘),
                 "normal_only" 仅法线
        seed: 保留参数 (当前为确定性输出, 无随机因素)

    Returns:
        heatmap: (N,) 归一化的可供性热力图, 值域 [0, 1]
    """
    pc = np.asarray(point_cloud, dtype=np.float64)
    N = len(pc)
    if N < 4:
        return np.ones(N, dtype=np.float32) / max(N, 1)

    # ── 1. 估计表面法线 (局部 PCA 最小特征值方向) ──
    k = min(30, N - 1)
    tree = KDTree(pc)
    _, idx = tree.query(pc, k=k + 1)
    normals = np.zeros_like(pc)
    for i in range(N):
        neighbors = pc[idx[i, 1:]]  # 排除自身
        centered = neighbors - neighbors.mean(axis=0)
        cov = centered.T @ centered / max(k - 1, 1)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        normals[i] = eigenvectors[:, 0]  # 最小特征值方向 = 法线
        # 确保法线朝上 (与 Z 轴正方向夹角 < 90°)
        if normals[i, 2] < 0:
            normals[i] = -normals[i]

    # 法线垂直度: cos(法线与Z轴夹角), 越接近1越好
    normal_upward = np.clip(normals[:, 2], 0, 1)

    # ── 2. Z 高度得分: 中上部最佳 ──
    z_vals = pc[:, 2]
    z_min, z_max = z_vals.min(), z_vals.max()
    if z_max > z_min:
        z_norm = (z_vals - z_min) / (z_max - z_min)
    else:
        z_norm = np.ones(N) * 0.5
    # 中上部 (0.65) 最佳, 极端顶/底降低
    z_mid = 0.65
    z_score = 1.0 - 2.0 * np.abs(z_norm - z_mid)
    z_score = np.clip(z_score, 0.2, 1.0)

    # ── 3. 中心得分: 靠近 XY 质心更稳定 ──
    centroid_xy = pc[:, :2].mean(axis=0)
    dist_xy = np.sqrt(((pc[:, :2] - centroid_xy) ** 2).sum(axis=1))
    dist_max = dist_xy.max()
    if dist_max > 1e-9:
        center_score = 1.0 - np.clip(dist_xy / (dist_max * 0.7), 0, 1)
    else:
        center_score = np.ones(N)

    # ── 综合 ──
    if method == "normal_only":
        hm = normal_upward
    elif method == "simple":
        # 简化版: 高度 0.45 + 中心 0.30 + 边缘 0.15 (与 _mock_predict 一致)
        edge_score = np.clip(dist_xy / (dist_max + 1e-9), 0, 1)
        hm = 0.45 * z_score + 0.30 * center_score + 0.15 * edge_score
    else:  # "default" (推荐)
        # 法线主导 + 位置辅助 (与 run_ycb_video_pipeline 内联版一致)
        hm = 0.50 * normal_upward + 0.25 * z_score + 0.15 * center_score

    hm = np.clip(hm, 0, 1)

    # min-max 归一化
    h_min, h_max = hm.min(), hm.max()
    if h_max - h_min > 1e-9:
        hm = (hm - h_min) / (h_max - h_min)
    else:
        hm = np.ones(N, dtype=np.float32) * 0.5

    return hm.astype(np.float32)


# ── 兼容别名 ────────────────────────────────────────────────
# 保留旧函数名以兼容现有调用方
_heuristic_heatmap = compute_heuristic_heatmap

# 测试
if __name__ == "__main__":
    pc = np.random.randn(2048, 3).astype(np.float32) * 0.1 + np.array([0, 0, 0.7])
    for method in ["default", "simple", "normal_only"]:
        hm = compute_heuristic_heatmap(pc, method=method)
        print(f"method={method}: shape={hm.shape}, range=[{hm.min():.4f}, {hm.max():.4f}], "
              f"mean={hm.mean():.4f}, std={hm.std():.6f}")
