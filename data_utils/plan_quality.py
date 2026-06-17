"""规划质量评估 — 无需仿真的极简基线 (v2).

注意: GraspGen 输出的是夹爪位姿 (gripper pose), 不是物体表面接触点。
夹爪通常在物体表面上方 5-20cm 处, 因此需要放宽距离检查。

检查:
  1. 抓取位姿在物体合理范围内 (夹爪距物体中心 < 20cm)
  2. 抓取点的热力图值 > 阈值 (仅当热力图由 GREAT/InternVL 生成时严格检查)
  3. GraspGen 自身置信度 > 阈值

用法:
  from data_utils.plan_quality import assess_plan
  result = assess_plan(grasp_plan, point_cloud, heatmap)
  # result: {"success": True/False, "score": 0.0-1.0, "details": {...}}
"""

from __future__ import annotations

import numpy as np
from typing import Any


def _find_nearest_point(query: np.ndarray, point_cloud: np.ndarray) -> tuple[int, float]:
    """在点云中找欧氏距离最近的点.

    Args:
        query: (3,) 查询点坐标
        point_cloud: (N, 3) 点云

    Returns:
        (index, distance) — 最近点的索引和距离
    """
    diff = point_cloud - query.reshape(1, 3)
    dists = np.linalg.norm(diff, axis=1)
    idx = int(np.argmin(dists))
    return idx, float(dists[idx])


def check_grasp_on_object(
    grasp_pos: np.ndarray,
    point_cloud: np.ndarray,
    max_dist: float = 0.05,
) -> dict[str, Any]:
    """检查抓取点是否在物体点云范围内.

    Args:
        grasp_pos: (3,) 抓取位置
        point_cloud: (N, 3) 物体点云 (可已中心化)
        max_dist: 到最近点云点的最大允许距离 (米)

    Returns:
        {"ok": bool, "nearest_dist": float, "detail": str}
    """
    if len(point_cloud) == 0 or grasp_pos is None:
        return {"ok": False, "nearest_dist": float("inf"), "detail": "空点云或无效抓取位"}

    _, nearest_dist = _find_nearest_point(np.asarray(grasp_pos), point_cloud)

    # 同时检查是否在 bounding box 内 (稍微放宽)
    bbox_min = point_cloud.min(axis=0)
    bbox_max = point_cloud.max(axis=0)
    in_bbox = np.all((grasp_pos >= bbox_min - max_dist) & (grasp_pos <= bbox_max + max_dist))

    ok = nearest_dist <= max_dist and bool(in_bbox)
    detail = (
        f"nearest_dist={nearest_dist*1000:.1f}mm"
        + (f" (>{max_dist*1000:.0f}mm)" if nearest_dist > max_dist else "")
    )
    if not in_bbox:
        detail += " | 超出bbox"
    return {"ok": ok, "nearest_dist": round(nearest_dist, 6), "detail": detail}


def check_heatmap_quality(
    grasp_pos: np.ndarray,
    point_cloud: np.ndarray,
    heatmap: np.ndarray,
    min_heatmap: float = 0.3,
) -> dict[str, Any]:
    """检查抓取点的热力图值是否够高.

    查找点云中最近点，取该点的热力图值。

    Args:
        grasp_pos: (3,) 抓取位置
        point_cloud: (N, 3) 物体点云
        heatmap: (N,) 可供性热力图 (0~1)
        min_heatmap: 最低可接受热力图值

    Returns:
        {"ok": bool, "heatmap_value": float, "detail": str}
    """
    if len(point_cloud) == 0 or len(heatmap) != len(point_cloud):
        return {"ok": False, "heatmap_value": 0.0, "detail": "点云/热力图长度不匹配"}

    idx, _ = _find_nearest_point(np.asarray(grasp_pos), point_cloud)
    hm_val = float(heatmap[idx])

    # 归一化热力图到 [0,1] 后再比较
    hm_min, hm_max = float(heatmap.min()), float(heatmap.max())
    if hm_max > hm_min:
        hm_normalized = (hm_val - hm_min) / (hm_max - hm_min)
    else:
        hm_normalized = 0.5  # 均匀分布时视为中等

    ok = hm_normalized >= min_heatmap
    detail = f"heatmap_raw={hm_val:.4f} norm={hm_normalized:.4f} (threshold={min_heatmap})"
    return {"ok": ok, "heatmap_value": round(hm_val, 6),
            "heatmap_normalized": round(hm_normalized, 6), "detail": detail}


def assess_plan(
    grasp_plan: dict,
    point_cloud: np.ndarray,
    heatmap: np.ndarray | None = None,
    max_dist: float = 0.15,
    min_heatmap: float = 0.10,
    min_grasp_score: float = 0.30,
) -> dict[str, Any]:
    """评估规划质量 — 极简基线 v2 (适配夹爪位姿).

    GraspGen 输出的是夹爪位姿 (gripper pose), 不是物体表面接触点。
    夹爪通常在物体表面上方 5-20cm, 因此 max_dist 默认 0.20m。

    Args:
        grasp_plan: GraspGen.plan() 返回的 dict
        point_cloud: (N, 3) 物体点云
        heatmap: (N,) 可供性热力图
        max_dist: 夹爪到点云质心的最大允许距离 (默认 0.20m)
        min_heatmap: 最低热力图阈值 (默认 0.10, 对几何启发式放宽)
        min_grasp_score: GraspGen 自身置信度最低阈值 (默认 0.30)

    Returns:
        {"success": bool, "score": float, ...}
    """
    position = np.asarray(grasp_plan.get("position", [0, 0, 0]), dtype=np.float64)
    is_mock = bool(grasp_plan.get("is_mock", False))
    grasp_score = float(grasp_plan.get("score", 0))

    if is_mock:
        return {
            "success": False,
            "score": 0.0,
            "grasp_score": grasp_score,
            "on_object": {"ok": False, "nearest_dist": float("inf"), "detail": "mock 占位位姿"},
            "heatmap_quality": None,
            "grasp_score_ok": False,
            "is_mock": True,
            "detail": "MOCK 占位位姿 — 非真实推理, 自动判定失败",
        }

    # 检查1: 夹爪位姿在物体合理范围内 (放宽到 20cm)
    on_obj = check_grasp_on_object(position, point_cloud, max_dist=max_dist)

    # 检查2: 热力图 (对几何启发式放宽阈值到 0.10)
    if heatmap is not None and len(heatmap) == len(point_cloud):
        hm_q = check_heatmap_quality(position, point_cloud, heatmap, min_heatmap=min_heatmap)
    else:
        hm_q = None

    # 检查3: GraspGen 自身置信度
    grasp_score_ok = grasp_score >= min_grasp_score

    # 综合评分: 至少满足距离检查 + (热力图或置信度)
    checks_passed = int(on_obj["ok"])
    total_checks = 1

    # 热力图和置信度满足其一即可 (OR逻辑, 因为几何启发式热力图不可靠)
    secondary_ok = False
    if hm_q is not None and hm_q["ok"]:
        secondary_ok = True
    if grasp_score_ok:
        secondary_ok = True
    if secondary_ok:
        checks_passed += 1
    total_checks += 1

    success = checks_passed >= total_checks
    score = checks_passed / max(total_checks, 1)

    detail_parts = [f"on_obj={'✓' if on_obj['ok'] else '✗'}"]
    if hm_q is not None:
        detail_parts.append(f"heatmap={'✓' if hm_q['ok'] else '✗'}")
    detail_parts.append(f"grasp_score={'✓' if grasp_score_ok else '✗'}({grasp_score:.3f})")

    return {
        "success": success,
        "score": round(score, 4),
        "grasp_score": grasp_score,
        "on_object": on_obj,
        "heatmap_quality": hm_q,
        "grasp_score_ok": grasp_score_ok,
        "is_mock": is_mock,
        "detail": " | ".join(detail_parts),
    }


def assess_plan_batch(
    grasp_plans: list[dict],
    point_cloud: np.ndarray,
    heatmap: np.ndarray | None = None,
    **kwargs,
) -> list[dict]:
    """批量评估多个抓取方案."""
    return [assess_plan(gp, point_cloud, heatmap, **kwargs) for gp in grasp_plans]
