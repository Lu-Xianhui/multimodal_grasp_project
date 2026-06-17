#!/usr/bin/env python3
"""
基于内容哈希的 InternVL 推理结果缓存 (v1)

P3-C2: InternVL 推理具有确定性 (temperature=0.0, do_sample=False),
因此相同图像+物品+指令的组合始终产生相同输出。
本模块通过图像 SHA256 哈希实现确定性缓存,
避免重复 VLM 推理 (每次节省 ~9s)。

多层缓存结构:
  {cache_dir}/
    {object_name}/
      {image_sha256[:16]}/
        heatmap.npy          ← GREAT 热力图 (L1)
        internvl_text.json   ← InternVL 原始输出 (L2)
        metadata.json        ← 缓存元数据
    manifest.json            ← 全局索引

缓存完整性检测:
  - 扫描数据集, 计算每帧的哈希, 与 manifest 对比
  - 报告: 已缓存/缺失/过期 (模型版本变更)
  - 仅对缺失条目触发推理

用法:
    from data_utils.hash_cache import HashCache
    cache = HashCache("results/eval/internvl_hash_cache")
    
    # 尝试命中
    result = cache.load(rgb_image, object_name, instruction)
    if result:
        heatmap, text_record = result
    else:
        heatmap = ap.predict(rgb, pc, instruction, object_name=obj_name)
        cache.save(rgb, object_name, instruction, heatmap, ap.get_last_prompt_record())
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


# ── 工具函数 ────────────────────────────────────────────────

def _image_to_sha256(rgb_image: np.ndarray) -> str:
    """计算 RGB 图像 (H,W,3) uint8 的 SHA256 哈希."""
    data = np.asarray(rgb_image, dtype=np.uint8).tobytes()
    return hashlib.sha256(data).hexdigest()


def _hash_cache_key(object_name: str, image_hash: str) -> str:
    """生成缓存子目录名: {object}/{hash_prefix}."""
    obj = (object_name or "unknown").replace(" ", "_").replace("/", "_")
    return f"{obj}/{image_hash[:16]}"


@dataclass
class HashCacheStats:
    """哈希缓存统计."""
    hits: int = 0
    misses: int = 0
    saved: int = 0
    errors: int = 0
    checked: int = 0  # 完整性检测扫描数

    @property
    def total(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / max(self.total, 1)

    def summary(self) -> str:
        return (
            f"HashCache: {self.total}次查询, 命中{self.hits}次"
            f"({self.hit_rate:.1%}), 新增{self.saved}条, 错误{self.errors}次"
        )


class HashCache:
    """基于图像内容哈希的 InternVL+GREAT 推理结果缓存.

    确定性保证: InternVL temperature=0.0, do_sample=False.
    同一张图片 + 同一物品 + 同一指令 → 相同的输出 → 可直接缓存复用.
    """

    def __init__(
        self,
        cache_dir: str | Path = "internvl_hash_cache",
        enabled: bool = True,
        model_version: str = "InternVL3_5-8B",
    ):
        self.cache_dir = Path(cache_dir)
        self.enabled = enabled
        self.model_version = model_version
        self.stats = HashCacheStats()
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._load_manifest()

    # ── Manifest ─────────────────────────────────────────────

    def _manifest_path(self) -> Path:
        return self.cache_dir / "manifest.json"

    def _load_manifest(self):
        mp = self._manifest_path()
        if mp.exists():
            try:
                with open(mp, "r") as f:
                    self._manifest = json.load(f)
            except Exception:
                self._manifest = {"entries": {}, "model_version": self.model_version}
        else:
            self._manifest = {"entries": {}, "model_version": self.model_version}

    def _save_manifest(self):
        if not self.enabled:
            return
        try:
            with open(self._manifest_path(), "w") as f:
                json.dump(self._manifest, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    # ── 核心 API ─────────────────────────────────────────────

    def load(
        self,
        rgb_image: np.ndarray,
        object_name: str,
        instruction: str = "",
    ) -> tuple[np.ndarray | None, dict | None]:
        """尝试从缓存加载热力图和 InternVL 文本.

        Args:
            rgb_image: RGB 图像 (H,W,3) uint8
            object_name: 物体名称
            instruction: 任务指令 (用于验证缓存一致性)

        Returns:
            (heatmap, text_record) 或 (None, None) 如果未命中
        """
        if not self.enabled:
            self.stats.misses += 1
            return None, None

        try:
            img_hash = _image_to_sha256(rgb_image)
            key = _hash_cache_key(object_name, img_hash)
            entry_dir = self.cache_dir / key

            hm_path = entry_dir / "heatmap.npy"
            text_path = entry_dir / "internvl_text.json"
            meta_path = entry_dir / "metadata.json"

            if not hm_path.exists() or not text_path.exists():
                self.stats.misses += 1
                return None, None

            # 验证缓存元数据 (模型版本一致性)
            if meta_path.exists():
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                if meta.get("model_version") != self.model_version:
                    print(f"  [HashCache] 模型版本变更 ({meta.get('model_version')} → {self.model_version}), "
                          f"缓存失效: {key}")
                    self.stats.misses += 1
                    return None, None

            hm = np.load(str(hm_path)).astype(np.float32)
            with open(text_path, "r", encoding="utf-8") as f:
                text_record = json.load(f)

            # 验证指令一致性 (可选)
            cached_instr = meta.get("instruction", "") if meta_path.exists() else ""
            if instruction and cached_instr and instruction.strip() != cached_instr.strip():
                print(f"  [HashCache] 指令变更, 缓存可能不匹配: '{cached_instr[:50]}' vs '{instruction[:50]}'")

            self.stats.hits += 1
            return hm, text_record

        except Exception as e:
            self.stats.errors += 1
            print(f"  [HashCache] 加载错误: {e}")
            return None, None

    def save(
        self,
        rgb_image: np.ndarray,
        object_name: str,
        instruction: str,
        heatmap: np.ndarray,
        text_record: dict | None = None,
    ):
        """保存推理结果到哈希缓存.

        Args:
            rgb_image: RGB 图像 (H,W,3) uint8
            object_name: 物体名称
            instruction: 任务指令
            heatmap: GREAT 热力图 (N,) float32
            text_record: InternVL 输出记录 (dict)
        """
        if not self.enabled:
            return

        try:
            img_hash = _image_to_sha256(rgb_image)
            key = _hash_cache_key(object_name, img_hash)
            entry_dir = self.cache_dir / key
            entry_dir.mkdir(parents=True, exist_ok=True)

            # L1: 热力图
            np.save(str(entry_dir / "heatmap.npy"), heatmap.astype(np.float32))

            # L2: InternVL 文本
            if text_record:
                with open(entry_dir / "internvl_text.json", "w", encoding="utf-8") as f:
                    json.dump(text_record, f, ensure_ascii=False, indent=2)

            # 元数据
            meta = {
                "object_name": object_name,
                "image_hash": img_hash,
                "image_shape": list(rgb_image.shape),
                "instruction": instruction,
                "model_version": self.model_version,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "heatmap_shape": list(heatmap.shape),
            }
            with open(entry_dir / "metadata.json", "w") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

            # 更新 manifest
            self._manifest["entries"][key] = {
                "image_hash": img_hash,
                "object_name": object_name,
                "timestamp": meta["timestamp"],
            }
            self._save_manifest()

            # P4: 同时保存缩略图供报告可视化
            try:
                import cv2
                thumb = cv2.resize(rgb_image, (320, 240))
                cv2.imwrite(str(entry_dir / "rgb_thumb.jpg"), cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR))
            except Exception:
                pass

            self.stats.saved += 1

        except Exception as e:
            self.stats.errors += 1
            print(f"  [HashCache] 保存错误: {e}")

    # ── P3-C3: 缓存完整性检测 ────────────────────────────────

    def check_completeness(
        self,
        dataset_items: list[dict],
    ) -> dict:
        """扫描数据集, 检测缓存完整性.

        Args:
            dataset_items: [{"rgb": np.ndarray, "object_name": str, "instruction": str}, ...]

        Returns:
            {
                "total": int,
                "cached": int,
                "missing": int,
                "stale": int,       # 模型版本不匹配
                "missing_items": [{"object_name": str, "image_hash": str}, ...],
            }
        """
        result = {"total": len(dataset_items), "cached": 0, "missing": 0, "stale": 0, "missing_items": []}

        for item in dataset_items:
            self.stats.checked += 1
            try:
                rgb = item.get("rgb")
                obj = item.get("object_name", "unknown")
                if rgb is None:
                    result["missing"] += 1
                    result["missing_items"].append({"object_name": obj, "image_hash": "N/A", "reason": "no_rgb"})
                    continue

                img_hash = _image_to_sha256(rgb)
                key = _hash_cache_key(obj, img_hash)
                entry_dir = self.cache_dir / key
                meta_path = entry_dir / "metadata.json"

                if not entry_dir.exists() or not (entry_dir / "heatmap.npy").exists():
                    result["missing"] += 1
                    result["missing_items"].append({"object_name": obj, "image_hash": img_hash[:16]})
                elif meta_path.exists():
                    with open(meta_path, "r") as f:
                        meta = json.load(f)
                    if meta.get("model_version") != self.model_version:
                        result["stale"] += 1
                    else:
                        result["cached"] += 1
                else:
                    result["cached"] += 1

            except Exception as e:
                result["missing"] += 1
                result["missing_items"].append({"object_name": item.get("object_name", "?"), "error": str(e)[:100]})

        return result

    def clear(self):
        """清空所有缓存."""
        if self.cache_dir.exists():
            import shutil
            shutil.rmtree(str(self.cache_dir))
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._manifest = {"entries": {}, "model_version": self.model_version}
        self.stats = HashCacheStats()

    def size_mb(self) -> float:
        """缓存目录大小 (MB)."""
        if not self.cache_dir.exists():
            return 0.0
        total = 0
        for f in self.cache_dir.rglob("*"):
            if f.is_file():
                total += f.stat().st_size
        return total / (1024 * 1024)

    # ── P4: 报告与可视化导出 ─────────────────────────────────

    def export_for_report(self, output_path: str | Path = None) -> dict:
        """导出缓存索引供报告和可视化使用.

        生成 JSON 索引文件, 按物体分组列出所有缓存条目,
        方便挑选代表性样本展示在论文/报告中.

        Returns:
            {
                "model_version": str,
                "total_entries": int,
                "by_object": {
                    "025_mug": [{
                        "object_name": "025_mug",
                        "image_hash_short": "abc123...",
                        "instruction": "pick up the mug",
                        "graspable_parts": ["handle", "body"],
                        "text_human": "...",
                        "text_object": "...",
                        "heatmap_path": "025_mug/abc123/heatmap.npy",
                        "text_path": "025_mug/abc123/internvl_text.json",
                        "image_path": "025_mug/abc123/rgb_thumb.jpg",
                    }, ...],
                },
                "summary": {"per_object_counts": {...}}
            }
        """
        index = {
            "model_version": self.model_version,
            "total_entries": 0,
            "by_object": {},
            "summary": {"per_object_counts": {}},
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

        for key, entry_info in self._manifest.get("entries", {}).items():
            obj_name = entry_info.get("object_name", "unknown")
            entry_dir = self.cache_dir / key
            text_path = entry_dir / "internvl_text.json"
            meta_path = entry_dir / "metadata.json"

            if not text_path.exists():
                continue

            try:
                with open(text_path, "r", encoding="utf-8") as f:
                    text_data = json.load(f)
            except Exception:
                text_data = {}

            meta = {}
            if meta_path.exists():
                try:
                    with open(meta_path, "r") as f:
                        meta = json.load(f)
                except Exception:
                    pass

            record = {
                "object_name": obj_name,
                "image_hash_short": entry_info.get("image_hash", "")[:16],
                "image_shape": meta.get("image_shape", []),
                "instruction": meta.get("instruction", ""),
                "heatmap_path": str(entry_dir / "heatmap.npy"),
                "text_path": str(text_path),
                "image_path": str(entry_dir / "rgb_thumb.jpg"),
                "timestamp": meta.get("timestamp", ""),
                "graspable_parts": text_data.get("graspable_parts", []),
                "object_contact_parts": text_data.get("object_contact_parts", []),
                "text_human": text_data.get("text_human", [""])[0] if text_data.get("text_human") else "",
                "text_object": text_data.get("text_object", [""])[0] if text_data.get("text_object") else "",
                "prompt_source": text_data.get("source", text_data.get("prompt_source", "")),
                "interaction_type": text_data.get("interaction_type", ""),
            }

            if obj_name not in index["by_object"]:
                index["by_object"][obj_name] = []
            index["by_object"][obj_name].append(record)
            index["total_entries"] += 1

        for obj_name, entries in index["by_object"].items():
            index["summary"]["per_object_counts"][obj_name] = len(entries)

        if output_path:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", encoding="utf-8") as f:
                json.dump(index, f, ensure_ascii=False, indent=2)
            print(f"[HashCache] 报告索引已导出: {out} ({index['total_entries']} 条目, "
                  f"{len(index['by_object'])} 物体)")

        return index

    def query_by_object(self, object_name: str) -> list[dict]:
        """查询指定物体的所有缓存条目 (供可视化挑选).

        Args:
            object_name: YCB 物体名称 (如 "025_mug")

        Returns:
            [{"image_hash": str, "text_data": dict, "heatmap_path": str, ...}, ...]
        """
        obj = object_name.replace(" ", "_").replace("/", "_")
        results = []
        for key, entry_info in self._manifest.get("entries", {}).items():
            if entry_info.get("object_name", "").replace(" ", "_") != obj:
                continue
            entry_dir = self.cache_dir / key
            text_path = entry_dir / "internvl_text.json"
            if not text_path.exists():
                continue
            try:
                with open(text_path, "r", encoding="utf-8") as f:
                    text_data = json.load(f)
            except Exception:
                continue
            results.append({
                "image_hash": entry_info.get("image_hash", ""),
                "text_data": text_data,
                "heatmap_path": str(entry_dir / "heatmap.npy"),
                "text_path": str(text_path),
            })
        return results

    def get_all_objects(self) -> list[str]:
        """返回所有已缓存物体名称的排序列表."""
        objects = set()
        for entry_info in self._manifest.get("entries", {}).values():
            objects.add(entry_info.get("object_name", "unknown"))
        return sorted(objects)

    def save_thumbnail(self, rgb_image: np.ndarray, object_name: str):
        """保存 RGB 缩略图到缓存 (供可视化参考).

        Args:
            rgb_image: RGB 图像 (H,W,3) uint8
            object_name: 物体名称
        """
        if not self.enabled:
            return
        try:
            import cv2
            img_hash = _image_to_sha256(rgb_image)
            key = _hash_cache_key(object_name, img_hash)
            entry_dir = self.cache_dir / key
            entry_dir.mkdir(parents=True, exist_ok=True)
            thumb = cv2.resize(rgb_image, (320, 240))
            cv2.imwrite(str(entry_dir / "rgb_thumb.jpg"), cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR))
        except Exception:
            pass  # 缩略图保存失败不影响主流程


# ── 便捷工厂 ────────────────────────────────────────────────

def create_hash_cache(
    output_dir: str | Path,
    cache_subdir: str = "internvl_hash_cache",
    enabled: bool = True,
) -> HashCache:
    """基于输出目录创建哈希缓存实例."""
    return HashCache(
        cache_dir=Path(output_dir) / cache_subdir,
        enabled=enabled,
    )


# ── 测试 ────────────────────────────────────────────────────
if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        cache = HashCache(tmp, enabled=True)
        fake_rgb = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        fake_hm = np.random.rand(2048).astype(np.float32)
        fake_text = {"source": "internvl", "graspable_parts": ["handle", "body"]}

        # 测试保存
        cache.save(fake_rgb, "025_mug", "pick up the mug", fake_hm, fake_text)
        print(f"Saved. Stats: {cache.stats.summary()}")

        # 测试加载 (应命中)
        hm2, txt2 = cache.load(fake_rgb, "025_mug", "pick up the mug")
        assert hm2 is not None, "缓存应命中!"
        assert txt2 is not None, "文本缓存应命中!"
        print(f"Hit! Stats: {cache.stats.summary()}")

        # 测试不同图像 (应未命中)
        fake_rgb2 = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        hm3, _ = cache.load(fake_rgb2, "025_mug", "pick up the mug")
        assert hm3 is None, "不同图像应未命中!"
        print(f"Miss on different image. Stats: {cache.stats.summary()}")

        # 完整性检测
        items = [
            {"rgb": fake_rgb, "object_name": "025_mug", "instruction": "pick up the mug"},
            {"rgb": fake_rgb2, "object_name": "025_mug", "instruction": "pick up the mug"},
        ]
        completeness = cache.check_completeness(items)
        print(f"Completeness: {completeness}")

        print(f"Cache size: {cache.size_mb():.2f} MB")
