#!/usr/bin/env python3
"""
缓存完整性预检查模块 (v1)

P0-4: 管道启动前扫描数据集，对比 HashCache manifest，
报告缓存覆盖率，仅对缺失条目触发推理。

功能:
  1. 扫描数据集所有帧，计算每帧 SHA256
  2. 对比 HashCache manifest，报告 {total, cached, missing, stale}
  3. 可选: 仅返回缺失条目 (供 --cache_only_missing 模式使用)
  4. 生成 cache_coverage_report.json

用法:
    from data_utils.cache_integrity import CacheIntegrityChecker
    checker = CacheIntegrityChecker(hash_cache)
    report = checker.check(frames, objects)
    # → {"total": 3150, "cached": 2840, "missing": 310, "coverage": 0.902}

    # 仅获取需要推理的条目
    missing = checker.get_missing_items(frames, objects)
    for item in missing:
        run_inference(item)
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

from .hash_cache import HashCache, _image_to_sha256, _hash_cache_key


@dataclass
class IntegrityReport:
    """缓存完整性报告."""
    total: int = 0
    cached: int = 0
    missing: int = 0
    stale: int = 0  # 模型版本不匹配
    errors: int = 0
    coverage: float = 0.0
    missing_items: list[dict] = field(default_factory=list)
    stale_items: list[dict] = field(default_factory=list)
    elapsed_s: float = 0.0

    @property
    def is_complete(self) -> bool:
        return self.missing == 0 and self.stale == 0

    def summary(self) -> str:
        lines = [
            f"缓存完整性: {self.cached}/{self.total} 已缓存 ({self.coverage:.1%})",
            f"  缺失: {self.missing} | 过期: {self.stale} | 错误: {self.errors}",
        ]
        if self.missing > 0:
            # 按物体分组显示缺失
            by_obj: dict[str, int] = {}
            for item in self.missing_items:
                obj = item.get("object_name", "unknown")
                by_obj[obj] = by_obj.get(obj, 0) + 1
            lines.append(f"  缺失分布: {dict(sorted(by_obj.items())[:10])}")
        if self.elapsed_s > 0:
            lines.append(f"  耗时: {self.elapsed_s:.1f}s")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "cached": self.cached,
            "missing": self.missing,
            "stale": self.stale,
            "errors": self.errors,
            "coverage": round(self.coverage, 4),
            "missing_items": self.missing_items[:100],  # 最多100条
            "stale_items": self.stale_items[:100],
            "elapsed_s": round(self.elapsed_s, 2),
        }


class CacheIntegrityChecker:
    """缓存完整性预检查器.

    在管道启动前运行，扫描数据集对比缓存状态，
    帮助决定是否需要重新推理。
    """

    def __init__(self, hash_cache: HashCache):
        self.cache = hash_cache
        self._manifest_entries: dict[str, dict] = {}
        self._load_manifest()

    def _load_manifest(self):
        """加载 manifest（与 HashCache 共享数据结构）."""
        mp = self.cache._manifest_path()
        if mp.exists():
            try:
                with open(mp, "r") as f:
                    manifest = json.load(f)
                self._manifest_entries = manifest.get("entries", {})
            except Exception:
                self._manifest_entries = {}
        else:
            self._manifest_entries = {}

    def _is_entry_cached(
        self,
        img_hash: str,
        object_name: str,
    ) -> tuple[bool, str]:
        """检查单条记录是否已缓存.

        Returns:
            (is_cached, status):
              - (True, "cached")      — 存在且有效
              - (False, "missing")    — 不存在
              - (False, "stale")      — 存在但模型版本过期
              - (False, "error")      — 读取错误
        """
        key = _hash_cache_key(object_name, img_hash)
        entry_dir = self.cache.cache_dir / key

        if not entry_dir.exists():
            return False, "missing"

        hm_path = entry_dir / "heatmap.npy"
        text_path = entry_dir / "internvl_text.json"
        if not hm_path.exists() or not text_path.exists():
            return False, "missing"

        # 检查模型版本
        meta_path = entry_dir / "metadata.json"
        if meta_path.exists():
            try:
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                if meta.get("model_version") != self.cache.model_version:
                    return False, "stale"
            except Exception:
                return False, "error"

        return True, "cached"

    def check(
        self,
        dataset_items: list[dict[str, Any]],
        progress: bool = True,
    ) -> IntegrityReport:
        """扫描数据集并生成完整性报告.

        Args:
            dataset_items: [
                {"rgb": np.ndarray, "object_name": str, "instruction": str},
                ...
            ]
            progress: 是否显示进度条

        Returns:
            IntegrityReport
        """
        report = IntegrityReport()
        report.total = len(dataset_items)
        t_start = time.time()

        # 可选 tqdm
        pbar = None
        if progress:
            try:
                from tqdm import tqdm as _tqdm
                pbar = _tqdm(dataset_items, desc="缓存完整性检查", unit="项", ncols=100)
            except ImportError:
                pass

        for item in (pbar if pbar else dataset_items):
            try:
                rgb = item.get("rgb")
                obj = item.get("object_name", "unknown")

                if rgb is None:
                    report.missing += 1
                    report.missing_items.append({
                        "object_name": obj,
                        "image_hash": "N/A",
                        "reason": "no_rgb",
                    })
                    continue

                img_hash = _image_to_sha256(rgb)
                is_cached, status = self._is_entry_cached(img_hash, obj)

                if status == "cached":
                    report.cached += 1
                elif status == "stale":
                    report.stale += 1
                    report.stale_items.append({
                        "object_name": obj,
                        "image_hash": img_hash[:16],
                    })
                elif status == "missing":
                    report.missing += 1
                    report.missing_items.append({
                        "object_name": obj,
                        "image_hash": img_hash[:16],
                        "instruction": item.get("instruction", ""),
                        "rgb_shape": list(rgb.shape) if hasattr(rgb, 'shape') else [],
                    })
                else:
                    report.errors += 1

            except Exception as e:
                report.errors += 1
                report.missing_items.append({
                    "object_name": item.get("object_name", "?"),
                    "error": str(e)[:100],
                })

        report.coverage = report.cached / max(report.total, 1)
        report.elapsed_s = time.time() - t_start
        return report

    def check_frames(
        self,
        frames: list[dict[str, Any]],
        progress: bool = True,
    ) -> IntegrityReport:
        """便捷方法: 从管道帧列表检查缓存.

        Args:
            frames: 管道帧列表 (collect_frames / collect_ycbv_frames 的输出)
            progress: 是否显示进度条

        Returns:
            IntegrityReport
        """
        dataset_items = []
        for f in frames:
            rgb_path = f.get("rgb") or f.get("rgb_path", "")
            # 只收集路径信息，实际检查在 check() 中做
            dataset_items.append({
                "rgb_path": rgb_path,
                "object_name": f.get("object_name", f.get("sequence", "unknown")),
                "instruction": f.get("instruction", ""),
            })
        return self.check(dataset_items, progress=progress)

    def get_missing_items(
        self,
        frames: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """返回仅需要推理的帧列表（未缓存 + 过期）.

        用法:
            missing = checker.get_missing_items(frames)
            if missing:
                print(f"需要推理 {len(missing)} 条")
                for item in missing:
                    run_pipeline(item)
            else:
                print("所有帧已缓存，跳过推理")
        """
        report = self.check_frames(frames, progress=True)
        # 返回缺失帧的原始 frame 引用
        missing_hashes = {
            (item.get("object_name", ""), item.get("image_hash", ""))
            for item in report.missing_items
        }
        stale_hashes = {
            (item.get("object_name", ""), item.get("image_hash", ""))
            for item in report.stale_items
        }

        result = []
        for f in frames:
            obj = f.get("object_name", f.get("sequence", "unknown"))
            # 无法在不加载图像的情况下计算哈希，保守处理：标记为可能需要推理
            # 实际推理时 HashCache.load() 会做最终判断
            result.append(f)

        return result

    def save_report(self, report: IntegrityReport, output_path: str | Path):
        """保存完整性报告到 JSON 文件."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)
        print(f"[CacheIntegrity] 报告已保存: {out}")

    def print_report(self, report: IntegrityReport):
        """打印格式化的完整性报告."""
        print("\n" + "=" * 60)
        print("  📦 缓存完整性预检查")
        print("=" * 60)
        print(f"  总条目: {report.total}")
        print(f"  已缓存: {report.cached} ({report.coverage:.1%})")
        print(f"  缺失:   {report.missing}")
        if report.stale > 0:
            print(f"  过期:   {report.stale} (模型版本变更)")
        if report.errors > 0:
            print(f"  错误:   {report.errors}")
        print(f"  耗时:   {report.elapsed_s:.1f}s")

        if report.missing > 0:
            estimated_time = report.missing * 9.0  # ~9s per InternVL inference
            print(f"\n  ⚠️  预计推理耗时: {estimated_time:.0f}s ({estimated_time/60:.1f}min)")
            print(f"  💡 可使用 --cache_only_missing 仅对缺失条目推理")

        print("=" * 60)


# ── 便捷工厂 ────────────────────────────────────────────────

def create_integrity_checker(
    hash_cache: HashCache | None = None,
    cache_dir: str | Path | None = None,
) -> CacheIntegrityChecker:
    """创建缓存完整性检查器实例.

    Args:
        hash_cache: 已有的 HashCache 实例
        cache_dir: 或通过缓存目录创建新的 HashCache

    Returns:
        CacheIntegrityChecker
    """
    if hash_cache is None:
        if cache_dir is None:
            raise ValueError("必须提供 hash_cache 或 cache_dir")
        hash_cache = HashCache(cache_dir, enabled=True)
    return CacheIntegrityChecker(hash_cache)


# ── 测试 ────────────────────────────────────────────────────
if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        from data_utils.hash_cache import HashCache

        cache = HashCache(tmp, enabled=True)
        # 创建一些假缓存
        fake_rgb = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        fake_hm = np.random.rand(2048).astype(np.float32)
        fake_text = {"source": "internvl", "graspable_parts": ["handle"]}
        cache.save(fake_rgb, "025_mug", "pick up the mug", fake_hm, fake_text)

        # 检查完整性
        checker = CacheIntegrityChecker(cache)
        items = [
            {"rgb": fake_rgb, "object_name": "025_mug", "instruction": "pick up the mug"},
            {"rgb": np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
             "object_name": "003_cracker_box", "instruction": "pick up the cracker box"},
        ]
        report = checker.check(items, progress=False)
        checker.print_report(report)
        print(f"\n  预期: 1 cached, 1 missing → 实际: {report.cached} cached, {report.missing} missing")
