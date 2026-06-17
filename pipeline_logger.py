#!/usr/bin/env python3
"""
统一流水线日志系统 v1

为每一步（检测、分割、点云、热力图、抓取）写入结构化 JSON 日志，
便于后续调试和数据分析。每帧独立日志文件 + 全局汇总。

用法:
    from pipeline_logger import PipelineLogger
    logger = PipelineLogger(frame_dir)
    logger.log_yolo(bboxes)
    logger.log_sam(masks, mask_labels)
    logger.log_point_cloud(pc, metadata)
    logger.log_great(heatmap, prompt_record)
    logger.log_graspgen(grasp_result)
    logger.log_simulation(success, details)
    logger.finalize()
"""

import json, os, time
import numpy as np
from typing import Any


def _safe_serialize(obj: Any) -> Any:
    """递归地将 numpy 类型转换为 Python 原生类型，确保 JSON 可序列化."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _safe_serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_serialize(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _describe_array(arr: np.ndarray, name: str = "array") -> dict:
    """生成数组的诊断摘要."""
    if arr is None:
        return {"name": name, "present": False}
    arr = np.asarray(arr)
    info = {
        "name": name,
        "present": True,
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "size_bytes": int(arr.nbytes),
    }
    flat = arr.ravel()
    finite = np.isfinite(flat)
    if finite.any():
        info["min"] = float(flat[finite].min())
        info["max"] = float(flat[finite].max())
        info["mean"] = float(flat[finite].mean())
        info["std"] = float(flat[finite].std())
    else:
        info["min"] = info["max"] = info["mean"] = info["std"] = None
    info["n_finite"] = int(finite.sum())
    info["n_nan"] = int((~finite).sum())
    return info


class PipelineLogger:
    """每帧流水线步骤的结构化日志记录器."""

    def __init__(self, frame_dir: str, frame_name: str = ""):
        self.frame_dir = frame_dir
        self.frame_name = frame_name or os.path.basename(frame_dir)
        os.makedirs(frame_dir, exist_ok=True)
        self._log: dict[str, Any] = {
            "frame": self.frame_name,
            "timestamp_start": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "steps": {},
            "warnings": [],
            "errors": [],
        }
        self._step_times: dict[str, float] = {}

    def _start_step(self, step_name: str):
        self._step_times[step_name] = time.time()

    def _end_step(self, step_name: str, status: str = "ok", **data):
        elapsed = time.time() - self._step_times.get(step_name, time.time())
        self._log["steps"][step_name] = {
            "status": status,
            "elapsed_ms": round(elapsed * 1000, 1),
            **_safe_serialize(data),
        }

    def warn(self, message: str):
        self._log["warnings"].append(message)

    def error(self, message: str):
        self._log["errors"].append(message)

    # ── 各步骤日志方法 ─────────────────────────────────────────

    def log_yolo(self, bboxes: list[dict], rgb_shape: tuple = None):
        """记录 YOLO 检测结果."""
        self._start_step("yolo")
        bbox_summaries = []
        for b in (bboxes or []):
            bb_raw = b.get("bbox", [0, 0, 0, 0])
            bbox_summaries.append({
                "cls_name": str(b.get("cls_name", "unknown")),
                "conf": float(b.get("conf", 0)),
                "bbox": [int(v) for v in bb_raw],
                "source": str(b.get("source", "yolo")),
            })
        status = "ok" if bboxes else ("no_detection" if bboxes is not None else "skipped")
        self._end_step("yolo", status=status,
                       n_detections=len(bboxes or []),
                       bboxes=bbox_summaries,
                       rgb_shape=list(rgb_shape) if rgb_shape else None)

    def log_sam(self, masks: list[np.ndarray], mask_labels: list[dict] = None,
                rgb_shape: tuple = None, backend: str = "",
                mask_qualities: list[dict] = None):
        """记录 SAM 分割结果."""
        self._start_step("sam")
        mask_info = []
        for i, m in enumerate(masks or []):
            if m is None:
                mask_info.append({"index": i, "present": False})
                continue
            area_pct = float(m.mean() * 100)
            label_info = {}
            if mask_labels and i < len(mask_labels):
                label_info = mask_labels[i]
            entry = {
                "index": i,
                "area_pct": round(area_pct, 2),
                "shape": list(m.shape),
                "has_content": bool(m.max() > 0),
                "cls_name": label_info.get("cls_name", ""),
                "source": label_info.get("source", ""),
            }
            # 附加mask质量信息 (IoU, area_ratio)
            if mask_qualities and i < len(mask_qualities):
                q = mask_qualities[i]
                entry["iou"] = round(q.get("iou", 0), 4)
                entry["area_ratio"] = round(q.get("area_ratio", 0), 4)
                entry["quality_ok"] = q.get("ok", False)
                entry["quality_reason"] = q.get("reason", "")
            mask_info.append(entry)
        # 诊断: 检测异常大的 mask (>90% 面积可能是全图回退)
        for mi in mask_info:
            if mi.get("area_pct", 0) > 90:
                self.warn(f"SAM mask[{mi['index']}] covers {mi['area_pct']:.1f}% of image "
                          f"(possible full-image fallback for '{mi.get('cls_name', '?')}')")
            elif mi.get("area_pct", 0) < 0.1 and mi.get("has_content"):
                self.warn(f"SAM mask[{mi['index']}] covers only {mi['area_pct']:.2f}% "
                          f"(possibly too small for '{mi.get('cls_name', '?')}')")
            # 新增: mask-bbox 质量警告
            if not mi.get("quality_ok", True) and mi.get("quality_reason"):
                self.warn(f"SAM mask[{mi['index']}] bbox quality LOW: {mi['quality_reason']}")
        status = "ok" if masks else ("no_masks" if masks is not None else "skipped")
        self._end_step("sam", status=status,
                       n_masks=len(masks or []),
                       masks=mask_info,
                       backend=backend,
                       rgb_shape=list(rgb_shape) if rgb_shape else None)

    def log_point_cloud(self, pc: np.ndarray, masks_used: int = 1,
                         depth_scale: float = 1.0, camK: np.ndarray = None,
                         metadata: dict = None, chamfer_m: float = None):
        """记录点云提取结果."""
        self._start_step("point_cloud")
        pc_info = _describe_array(pc, "point_cloud")
        # 点云诊断: 检查是否包含桌面 (大量 Z≈0.65 的点)
        if pc is not None and len(pc) > 0:
            z_vals = pc[:, 2] if pc.ndim == 2 else []
            if len(z_vals) > 0:
                z_median = float(np.median(z_vals))
                pc_info["z_median"] = round(z_median, 4)
                pc_info["z_range"] = [round(float(z_vals.min()), 4), round(float(z_vals.max()), 4)]
                # 检查范围是否合理 (物体应在 0.5-0.85m 范围)
                if z_vals.max() - z_vals.min() > 0.5:
                    self.warn(f"Point cloud Z range {z_vals.min():.2f}-{z_vals.max():.2f}m "
                              f"(>0.5m, may include table/background)")
                centroid = pc.mean(axis=0)
                pc_info["centroid"] = [round(float(c), 4) for c in centroid]
        # 新增: Chamfer距离警告 (指示mask可能选错物体)
        if chamfer_m is not None:
            pc_info["chamfer_m"] = round(chamfer_m, 6)
            if chamfer_m > 0.05:
                self.warn(f"Point cloud Chamfer distance {chamfer_m:.4f}m (>5cm, "
                          f"mask may segment wrong object or PC is incomplete)")
            elif chamfer_m > 0.02:
                self.warn(f"Point cloud Chamfer distance {chamfer_m:.4f}m (>2cm, "
                          f"PC quality may be marginal)")
        status = "ok" if (pc is not None and len(pc) > 64) else "insufficient_points"
        self._end_step("point_cloud", status=status,
                       pc_summary=pc_info,
                       n_masks_used=masks_used,
                       depth_scale=depth_scale,
                       camK=_safe_serialize(camK.tolist() if camK is not None else None),
                       **(metadata or {}))

    def log_great(self, heatmap: np.ndarray, prompt_record: dict = None):
        """记录 GREAT 可供性热力图结果."""
        self._start_step("great")
        hm_info = _describe_array(heatmap, "heatmap")
        if heatmap is not None and len(heatmap) > 0:
            hm_std = float(heatmap.std())
            hm_info["std"] = round(hm_std, 6)
            if hm_std < 1e-6:
                self.warn("Heatmap has near-zero variance (possibly uniform/mock)")
        prompt_source = (prompt_record or {}).get("source", "none")
        status = "ok" if (heatmap is not None and len(heatmap) > 0) else "skipped"
        self._end_step("great", status=status,
                       heatmap_summary=hm_info,
                       prompt_source=prompt_source,
                       graspable_parts=_safe_serialize((prompt_record or {}).get("graspable_parts", [])))

    def log_graspgen(self, grasp_result: dict, pc_centroid=None):
        """记录 GraspGen 抓取规划结果."""
        self._start_step("graspgen")
        pos = grasp_result.get("position", [0, 0, 0])
        orn = grasp_result.get("orientation", [0, 0, 0, 1])
        score = float(grasp_result.get("score", 0))
        source = str(grasp_result.get("source", "unknown"))
        is_mock = source in ("mock", "contact_graspnet_mock")
        if is_mock:
            self.warn(f"GraspGen returned MOCK result (source={source}, score={score})")
        self._end_step("graspgen", status=("ok" if not is_mock else "mock"),
                       source=source,
                       is_mock=is_mock,
                       score=round(score, 4),
                       position=[round(float(v), 4) for v in (pos.tolist() if hasattr(pos, 'tolist') else list(pos))],
                       orientation=[round(float(v), 4) for v in (orn.tolist() if hasattr(orn, 'tolist') else list(orn))],
                       pc_centroid=[round(float(v), 4) for v in (pc_centroid.tolist() if hasattr(pc_centroid, 'tolist') else list(pc_centroid))] if pc_centroid is not None else None)

    def log_simulation(self, success: bool, details: dict = None):
        """记录 PyBullet 仿真结果."""
        self._start_step("simulation")
        self._end_step("simulation", status=("ok" if success else "fail"),
                       grasp_success=bool(success),
                       **(details or {}))

    def log_depth(self, depth_img: np.ndarray, depth_unit: str = "m",
                  fixed_range: tuple = None):
        """记录深度图诊断信息."""
        self._start_step("depth")
        d_info = _describe_array(depth_img, "depth")
        if depth_img is not None:
            d_flat = depth_img.ravel()
            finite = np.isfinite(d_flat) & (d_flat > 0)
            if finite.any():
                d_info["valid_min"] = round(float(d_flat[finite].min()), 4)
                d_info["valid_max"] = round(float(d_flat[finite].max()), 4)
                d_info["valid_pct"] = round(float(finite.mean() * 100), 1)
            if fixed_range:
                d_info["fixed_range"] = list(fixed_range)
        self._end_step("depth", status="ok",
                       depth_unit=depth_unit,
                       depth_summary=d_info)

    def log_rgb(self, rgb_img: np.ndarray):
        """记录 RGB 图像诊断信息."""
        self._start_step("rgb")
        info = _describe_array(rgb_img, "rgb")
        self._end_step("rgb", status="ok", rgb_summary=info)

    # ── 最终化 ─────────────────────────────────────────────────

    def finalize(self) -> str:
        """写入日志文件并返回路径."""
        self._log["timestamp_end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        total_elapsed = sum(
            s.get("elapsed_ms", 0) for s in self._log["steps"].values()
        )
        self._log["total_elapsed_ms"] = round(total_elapsed, 1)

        # 汇总步骤状态
        step_statuses = {
            name: step["status"]
            for name, step in self._log["steps"].items()
        }
        self._log["summary"] = {
            "n_steps": len(self._log["steps"]),
            "n_ok": sum(1 for s in step_statuses.values() if s == "ok"),
            "n_warn": sum(1 for s in step_statuses.values() if s == "mock"),
            "n_fail": sum(1 for s in step_statuses.values() if s in ("fail", "no_detection", "no_masks", "insufficient_points")),
            "n_skipped": sum(1 for s in step_statuses.values() if s == "skipped"),
            "n_warnings": len(self._log["warnings"]),
            "n_errors": len(self._log["errors"]),
            "steps": step_statuses,
        }

        log_path = os.path.join(self.frame_dir, "pipeline_log.json")
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(self._log, f, ensure_ascii=False, indent=2)
        return log_path


# ── 简单命令行测试 ──────────────────────────────────────────────
if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        logger = PipelineLogger(tmp, "test_frame")
        logger.log_rgb(np.zeros((480, 640, 3), dtype=np.uint8))
        logger.log_depth(np.ones((480, 640), dtype=np.float32) * 0.65, depth_unit="m")
        logger.log_yolo([
            {"bbox": [100, 150, 300, 350], "cls_name": "cracker_box", "conf": 0.95, "source": "aabb_projection"}
        ], rgb_shape=(480, 640))
        logger.log_sam(
            [np.ones((480, 640), dtype=np.uint8)],
            [{"index": 0, "cls_name": "cracker_box", "source": "aabb_projection"}],
            rgb_shape=(480, 640), backend="official_sam3"
        )
        logger.log_point_cloud(
            np.random.randn(2048, 3).astype(np.float32) * 0.05 + np.array([0, 0, 0.7]),
            depth_scale=1.0
        )
        logger.log_great(np.random.rand(2048).astype(np.float32),
                         {"source": "internvl", "graspable_parts": ["side", "top"]})
        logger.log_graspgen({
            "position": np.array([0.1, -0.05, 0.02]),
            "orientation": np.array([0, 0, 0, 1]),
            "score": 0.85,
            "source": "graspgen_local",
        }, pc_centroid=np.array([0.5, 0, 0.7]))
        logger.log_simulation(True, {"object_lifted": True})
        path = logger.finalize()
        print(f"日志已写入: {path}")
        with open(path) as f:
            print(f.read()[:500])
