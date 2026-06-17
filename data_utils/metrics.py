#!/usr/bin/env python3
"""
统一评估指标模块 (v1)
======================
合并项目中多处重复的 bbox IoU、mask IoU、cosine similarity 实现。

用法:
    from data_utils.metrics import compute_bbox_iou, compute_mask_iou, compute_cosine_similarity

    iou = compute_bbox_iou(bbox_a, bbox_b)
    miou = compute_mask_iou(pred_mask, gt_mask)
    sim = compute_cosine_similarity(hm_a, hm_b)
"""

from __future__ import annotations

import numpy as np


def compute_bbox_iou(bbox_a, bbox_b) -> float:
    """计算两个 bbox 的 IoU (Intersection over Union).

    Args:
        bbox_a: [x1, y1, x2, y2] 或可迭代的 4 个数值
        bbox_b: [x1, y1, x2, y2] 或可迭代的 4 个数值

    Returns:
        IoU 值 [0, 1]
    """
    x1 = max(bbox_a[0], bbox_b[0])
    y1 = max(bbox_a[1], bbox_b[1])
    x2 = min(bbox_a[2], bbox_b[2])
    y2 = min(bbox_a[3], bbox_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
    area_b = (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])
    union = area_a + area_b - inter
    return float(inter) / max(union, 1)


def compute_mask_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """计算两个二值 mask 的 IoU.

    Args:
        pred_mask: 预测 mask, 可以是 uint8 或 bool
        gt_mask: 真值 mask, 可以是 uint8 或 bool

    Returns:
        IoU 值 [0, 1]
    """
    pred = (np.asarray(pred_mask) > 0).astype(np.uint8)
    gt = (np.asarray(gt_mask) > 0).astype(np.uint8)
    # 确保形状匹配
    if pred.shape != gt.shape:
        import cv2
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
    inter = int((pred & gt).sum())
    union = int((pred | gt).sum())
    return float(inter) / max(union, 1)


def compute_cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """计算两个向量的余弦相似度.

    Args:
        a: 向量 (N,) 或可转换为 float32 的数组
        b: 向量 (N,)

    Returns:
        余弦相似度 [-1, 1]
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    # 截取较短长度
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    a, b = a[:n], b[:n]
    dot = float(np.dot(a, b))
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    return float(dot / (norm_a * norm_b))


# ── 向后兼容别名 ────────────────────────────────────────────
bbox_iou = compute_bbox_iou
mask_iou = compute_mask_iou
cosine_sim = compute_cosine_similarity


# ── 测试 ────────────────────────────────────────────────────
if __name__ == "__main__":
    # bbox IoU
    b1 = [10, 10, 100, 100]
    b2 = [50, 50, 150, 150]
    print(f"bbox IoU: {compute_bbox_iou(b1, b2):.3f}")

    # mask IoU
    m1 = np.zeros((100, 100), dtype=np.uint8)
    m1[20:80, 20:80] = 1
    m2 = np.zeros((100, 100), dtype=np.uint8)
    m2[30:90, 30:90] = 1
    print(f"mask IoU: {compute_mask_iou(m1, m2):.3f}")

    # cosine similarity
    v1 = np.array([1.0, 2.0, 3.0])
    v2 = np.array([1.5, 2.5, 3.5])
    print(f"cosine sim: {compute_cosine_similarity(v1, v2):.4f}")
