#!/usr/bin/env python3
"""
InternVL + GREAT 双层结果缓存模块 (共享)

层级:
  L1: 热力图 .npy 缓存 — 跳过整个 GREAT+InternVL 推理链
  L2: InternVL 文本 .json 缓存 — 保存 VLM 输出供复用/可视化

缓存键: {sequence_name}_{frame_id}_{object_name}
命中 L1 → 直接返回 heatmap, 跳过全部推理 (节省 ~9s InternVL + ~1s GREAT)
未命中 → 调用 affordance_predictor, 保存 L1+L2 缓存

用法:
    from data_utils.affordance_cache import AffordanceCache
    
    cache = AffordanceCache(cache_dir="results/eval/internvl_cache")
    
    # 尝试从缓存加载
    hm = cache.load_heatmap(seq_name, frame_id, obj_name)
    if hm is not None:
        # 缓存命中, 直接使用
        pass
    else:
        # 缓存未命中, 运行推理并保存
        hm = ap.predict(rgb, pc, instruction, object_name=obj_name)
        cache.save(seq_name, frame_id, obj_name, hm, ap.get_last_prompt_record())
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class CacheStats:
    """缓存统计."""
    hits: int = 0
    misses: int = 0
    saved: int = 0
    errors: int = 0
    
    @property
    def total(self) -> int:
        return self.hits + self.misses
    
    @property
    def hit_rate(self) -> float:
        return self.hits / max(self.total, 1)
    
    def summary(self) -> str:
        return (
            f"缓存: {self.total}次查询, 命中{self.hits}次"
            f"({self.hit_rate:.1%}), 新增{self.saved}条, 错误{self.errors}次"
        )


class AffordanceCache:
    """GREAT + InternVL 双层磁盘缓存."""
    
    def __init__(
        self,
        cache_dir: str | Path = "internvl_cache",
        enabled: bool = True,
    ):
        self.cache_dir = Path(cache_dir)
        self.enabled = enabled
        self.stats = CacheStats()
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def _make_key(self, seq_name: str, frame_id: str, obj_name: str) -> str:
        """生成缓存键: 序列_帧_物体."""
        obj_key = (obj_name or "unknown").replace(" ", "_").replace("/", "_")
        seq_key = (seq_name or "unknown").replace(" ", "_")
        fid_key = (frame_id or "0").replace(" ", "_")
        return f"{seq_key}_{fid_key}_{obj_key}"
    
    def _heatmap_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}_heatmap.npy"
    
    def _text_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}_internvl.json"
    
    # ── L1: 热力图 ──────────────────────────────────────────
    
    def load_heatmap(self, seq_name: str, frame_id: str, obj_name: str) -> np.ndarray | None:
        """L1 缓存: 加载热力图 .npy, 命中返回 array, 未命中返回 None."""
        if not self.enabled:
            return None
        key = self._make_key(seq_name, frame_id, obj_name)
        hp = self._heatmap_path(key)
        if hp.exists():
            try:
                hm = np.load(str(hp)).astype(np.float32)
                self.stats.hits += 1
                return hm
            except Exception:
                self.stats.errors += 1
        self.stats.misses += 1
        return None
    
    # ── L2: InternVL 文本 ───────────────────────────────────
    
    def load_internvl_text(self, seq_name: str, frame_id: str, obj_name: str) -> dict | None:
        """L2 缓存: 加载 InternVL 文本 .json, 命中返回 dict, 未命中返回 None."""
        if not self.enabled:
            return None
        key = self._make_key(seq_name, frame_id, obj_name)
        tp = self._text_path(key)
        if tp.exists():
            try:
                with open(tp, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return None
    
    # ── 保存 ────────────────────────────────────────────────
    
    def save_heatmap(self, seq_name: str, frame_id: str, obj_name: str, hm: np.ndarray):
        """保存热力图到 L1 缓存."""
        if not self.enabled:
            return
        try:
            key = self._make_key(seq_name, frame_id, obj_name)
            np.save(str(self._heatmap_path(key)), hm.astype(np.float32))
            self.stats.saved += 1
        except Exception as e:
            self.stats.errors += 1
            print(f"    ⚠️ 热力图缓存保存失败: {e}")
    
    def save_internvl_text(
        self,
        seq_name: str,
        frame_id: str,
        obj_name: str,
        prompt_record: dict | None,
        extra: dict | None = None,
    ):
        """保存 InternVL 文本到 L2 缓存."""
        if not self.enabled or prompt_record is None:
            return
        try:
            key = self._make_key(seq_name, frame_id, obj_name)
            record = {
                "sequence": seq_name,
                "frame_id": frame_id,
                "object_name": obj_name,
                "prompt_record": prompt_record,
            }
            if extra:
                record.update(extra)
            with open(str(self._text_path(key)), "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"    ⚠️ InternVL 文本缓存保存失败: {e}")
    
    def save(
        self,
        seq_name: str,
        frame_id: str,
        obj_name: str,
        hm: np.ndarray,
        prompt_record: dict | None = None,
        extra: dict | None = None,
    ):
        """同时保存 L1+L2 缓存."""
        self.save_heatmap(seq_name, frame_id, obj_name, hm)
        self.save_internvl_text(seq_name, frame_id, obj_name, prompt_record, extra)
    
    # ── 工具 ────────────────────────────────────────────────
    
    def clear(self):
        """清空所有缓存."""
        if self.cache_dir.exists():
            import shutil
            shutil.rmtree(str(self.cache_dir))
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.stats = CacheStats()
    
    def size_mb(self) -> float:
        """缓存目录大小 (MB)."""
        if not self.cache_dir.exists():
            return 0.0
        total = 0
        for f in self.cache_dir.rglob("*"):
            if f.is_file():
                total += f.stat().st_size
        return total / (1024 * 1024)


# ── P3-C1: 基于哈希的增强接口 ─────────────────────────────────

    def load_by_hash(
        self,
        rgb_image: np.ndarray,
        object_name: str,
    ) -> np.ndarray | None:
        """通过图像 SHA256 哈希加载热力图 (内容寻址).

        这是对现有字符串键缓存的补充层。
        优先使用此方法 — 它确保同一图像始终命中同一缓存,
        无论 sequence/frame_id 如何变化。

        Args:
            rgb_image: RGB 图像 (H,W,3) uint8
            object_name: 物体名称

        Returns:
            heatmap 或 None
        """
        if not self.enabled:
            return None
        import hashlib
        try:
            img_hash = hashlib.sha256(
                np.asarray(rgb_image, dtype=np.uint8).tobytes()
            ).hexdigest()
            obj_key = (object_name or "unknown").replace(" ", "_").replace("/", "_")
            key = f"hash_{obj_key}_{img_hash[:16]}"
            hp = self._heatmap_path(key)
            if hp.exists():
                try:
                    hm = np.load(str(hp)).astype(np.float32)
                    self.stats.hits += 1
                    return hm
                except Exception:
                    self.stats.errors += 1
            self.stats.misses += 1
            return None
        except Exception:
            self.stats.errors += 1
            return None

    def save_by_hash(
        self,
        rgb_image: np.ndarray,
        object_name: str,
        hm: np.ndarray,
        prompt_record: dict | None = None,
    ):
        """通过图像 SHA256 哈希保存热力图和 InternVL 文本.

        Args:
            rgb_image: RGB 图像 (H,W,3) uint8
            object_name: 物体名称
            hm: 热力图
            prompt_record: InternVL 输出记录
        """
        if not self.enabled:
            return
        import hashlib
        try:
            img_hash = hashlib.sha256(
                np.asarray(rgb_image, dtype=np.uint8).tobytes()
            ).hexdigest()
            obj_key = (object_name or "unknown").replace(" ", "_").replace("/", "_")
            key = f"hash_{obj_key}_{img_hash[:16]}"
            np.save(str(self._heatmap_path(key)), hm.astype(np.float32))
            if prompt_record:
                self.save_internvl_text("hash", img_hash[:16], object_name, prompt_record)
            self.stats.saved += 1
        except Exception as e:
            self.stats.errors += 1
            print(f"    ⚠️  哈希缓存保存失败: {e}")

    def check_cache_completeness(
        self,
        dataset_items: list[dict],
    ) -> dict:
        """P3-C3: 扫描数据集检测缓存完整性.

        Args:
            dataset_items: [{"rgb": np.ndarray, "object_name": str}, ...]

        Returns:
            {"total": int, "cached": int, "missing": int, "missing_items": [...]}
        """
        import hashlib
        result = {"total": len(dataset_items), "cached": 0, "missing": 0, "missing_items": []}
        for item in dataset_items:
            try:
                rgb = item.get("rgb")
                obj = item.get("object_name", "unknown")
                if rgb is None:
                    result["missing"] += 1
                    continue
                img_hash = hashlib.sha256(
                    np.asarray(rgb, dtype=np.uint8).tobytes()
                ).hexdigest()
                obj_key = obj.replace(" ", "_").replace("/", "_")
                key = f"hash_{obj_key}_{img_hash[:16]}"
                if self._heatmap_path(key).exists():
                    result["cached"] += 1
                else:
                    result["missing"] += 1
                    result["missing_items"].append({
                        "object_name": obj,
                        "image_hash": img_hash[:16],
                    })
            except Exception:
                result["missing"] += 1
        return result

# ── 便捷工厂 ────────────────────────────────────────────────

def create_cache(
    output_dir: str | Path,
    cache_subdir: str = "internvl_cache",
    enabled: bool = True,
) -> AffordanceCache:
    """基于输出目录创建缓存实例."""
    return AffordanceCache(
        cache_dir=Path(output_dir) / cache_subdir,
        enabled=enabled,
    )
