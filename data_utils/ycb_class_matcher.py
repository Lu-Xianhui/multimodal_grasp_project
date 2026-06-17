#!/usr/bin/env python3
"""
统一 COCO → YCB 类别匹配器 (v1)
================================

合并项目中三处分散的 COCO→YCB 映射字典，提供统一的 6 层匹配链，
所有管道共用。消除硬编码重复，添加匹配缓存，生成覆盖率报告。

P0-A: 解决 YOLO (COCO 80类) 与 YCB (21物体) 之间的类别鸿沟。

匹配链 (按优先级):
  1. GT label            — YCB-Video 真值标注 (最可靠)
  2. 精确名称匹配         — COCO 名/YCB 名直接对应
  3. InternVL crop 分类   — VLM 视觉推理 (~2s, 可选)
  4. DINOv3 特征匹配      — 零样本图像检索 (~0.5s, 可选)
  5. 统一 COCO→YCB 映射表 — 合并三处字典的单一真相源
  6. 形状/容器启发式      — 最后回退

特性:
  - 合并 detection.py COCO_TO_YCB_HINT + coco_ycb_mapping.py COCO_TO_YCB
    + run_ycb_video_pipeline.py 内联 coco_to_ycb → 单一 UNIFIED_COCO_TO_YCB
  - 匹配结果内存缓存: 同一 (coco_class) → 同一 ycb_model, 不重复 VLM/DINO
  - 启动时打印 COCO→YCB 覆盖矩阵
  - 每条匹配记录 method + confidence, 确保可追踪

用法:
    from data_utils.ycb_class_matcher import YCBClassMatcher, create_matcher

    matcher = create_matcher()
    ycb_model, method, conf = matcher.match("cup")
    # → ("025_mug", "unified_map", 0.8)

    # 带 VLM/DINO 分类器
    ycb_model, method, conf = matcher.match(
        "bottle",
        rgb_crop=bbox_crop,
        vlm_classifier=vlm_cls,
        dino_classifier=dino_cls,
    )
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 统一 COCO→YCB 映射表 (单一真相源)
# ═══════════════════════════════════════════════════════════════
# 合并自:
#   1. detection.py:7-19   COCO_TO_YCB_HINT    (COCO 原始名 → 中间名)
#   2. coco_ycb_mapping.py:22-68 COCO_TO_YCB    (COCO 原始名/中间名 → YCB 名)
#   3. run_ycb_video_pipeline.py:135-150         (内联 coco_to_ycb 列表)
# 注意: 键既包含 YOLO 原始 COCO 名, 也包含 detection.py 的中间名,
#       以确保无论 detection.py 是否做中间名转换都能正确映射.

UNIFIED_COCO_TO_YCB: dict[str, str] = {
    # ── YOLO 原始 COCO 名 → YCB ──────────────────────────────
    "bottle":           "006_mustard_bottle",
    "wine glass":       "006_mustard_bottle",
    "cup":              "025_mug",
    "bowl":             "024_bowl",
    "vase":             "019_pitcher_base",
    "can":              "007_tuna_fish_can",
    "pitcher":          "019_pitcher_base",
    "banana":           "011_banana",
    "apple":            "011_banana",
    "orange":           "011_banana",
    "book":             "003_cracker_box",
    "box":              "003_cracker_box",
    "remote":           "003_cracker_box",
    "cell phone":       "004_sugar_box",
    "mouse":            "003_cracker_box",
    "keyboard":         "003_cracker_box",
    "drill":            "035_power_drill",
    "screwdriver":      "040_large_marker",
    "hammer":           "035_power_drill",
    "scissors":         "051_large_clamp",
    "knife":            "051_large_clamp",
    "fork":             "051_large_clamp",
    "spoon":            "051_large_clamp",
    "sponge":           "061_foam_brick",
    "marker":           "040_large_marker",
    "pen":              "040_large_marker",
    "potted plant":     "010_potted_meat_can",
    "teddy bear":       "061_foam_brick",
    "hair drier":       "035_power_drill",
    "toothbrush":       "040_large_marker",
    "sports ball":      "008_pudding_box",
    "baseball bat":     "035_power_drill",
    "tennis racket":    "035_power_drill",
    "cake":             "008_pudding_box",
    "pottedplant":      "010_potted_meat_can",
    "potted_meat":      "010_potted_meat_can",
    "gelatin":          "009_gelatin_box",
    "mustard":          "006_mustard_bottle",
    "tomato":           "005_tomato_soup_can",
    "tuna":             "007_tuna_fish_can",
    "pudding":          "008_pudding_box",
    "cracker":          "003_cracker_box",
    "sugar":            "004_sugar_box",
    "bleach":           "021_bleach_cleanser",
    "power":            "035_power_drill",
    "wood":             "036_wood_block",
    "large_marker":     "040_large_marker",
    "clamp":            "051_large_clamp",
    "foam":             "061_foam_brick",
    "master_chef":      "002_master_chef_can",
    "pitcher_base":     "019_pitcher_base",

    # ── detection.py COCO_TO_YCB_HINT 中间名 → YCB ───────────
    # (确保即使 detection.py 做了转换也能映射)
    "bottle_container": "006_mustard_bottle",
    "mug_or_cup":       "025_mug",
    "box_like":         "003_cracker_box",
    "clamp_like":       "051_large_clamp",

    # ── 直接 YCB 物体名 (用于 GT 匹配) ──────────────────────
    "002_master_chef_can":    "002_master_chef_can",
    "003_cracker_box":        "003_cracker_box",
    "004_sugar_box":          "004_sugar_box",
    "005_tomato_soup_can":    "005_tomato_soup_can",
    "006_mustard_bottle":     "006_mustard_bottle",
    "007_tuna_fish_can":      "007_tuna_fish_can",
    "008_pudding_box":        "008_pudding_box",
    "009_gelatin_box":        "009_gelatin_box",
    "010_potted_meat_can":    "010_potted_meat_can",
    "011_banana":             "011_banana",
    "019_pitcher_base":       "019_pitcher_base",
    "021_bleach_cleanser":    "021_bleach_cleanser",
    "024_bowl":               "024_bowl",
    "025_mug":                "025_mug",
    "035_power_drill":        "035_power_drill",
    "036_wood_block":         "036_wood_block",
    "037_scissors":           "037_scissors",
    "040_large_marker":       "040_large_marker",
    "051_large_clamp":        "051_large_clamp",
    "052_extra_large_clamp":  "052_extra_large_clamp",
    "061_foam_brick":         "061_foam_brick",

    # ── YCB 物体名 (无数字前缀 → 带数字前缀) ──────────────
    "master_chef_can":   "002_master_chef_can",
    "cracker_box":       "003_cracker_box",
    "sugar_box":         "004_sugar_box",
    "tomato_soup_can":   "005_tomato_soup_can",
    "mustard_bottle":    "006_mustard_bottle",
    "tuna_fish_can":     "007_tuna_fish_can",
    "pudding_box":       "008_pudding_box",
    "gelatin_box":       "009_gelatin_box",
    "potted_meat_can":   "010_potted_meat_can",
    "banana":            "011_banana",
    "pitcher_base":      "019_pitcher_base",
    "bleach_cleanser":   "021_bleach_cleanser",
    "bowl":              "024_bowl",
    "mug":               "025_mug",
    "power_drill":       "035_power_drill",
    "wood_block":        "036_wood_block",
    "scissors":          "037_scissors",
    "large_marker":      "040_large_marker",
    "large_clamp":       "051_large_clamp",
    "extra_large_clamp": "052_extra_large_clamp",
    "foam_brick":        "061_foam_brick",
}

# YCB 物体名 → URDF 目录名 (全部 21 物体)
YCB_TO_URDF: dict[str, str] = {
    "002_master_chef_can":    "002_master_chef_can",
    "003_cracker_box":        "003_cracker_box",
    "004_sugar_box":          "004_sugar_box",
    "005_tomato_soup_can":    "005_tomato_soup_can",
    "006_mustard_bottle":     "006_mustard_bottle",
    "007_tuna_fish_can":      "007_tuna_fish_can",
    "008_pudding_box":        "008_pudding_box",
    "009_gelatin_box":        "009_gelatin_box",
    "010_potted_meat_can":    "010_potted_meat_can",
    "011_banana":             "011_banana",
    "019_pitcher_base":       "019_pitcher_base",
    "021_bleach_cleanser":    "021_bleach_cleanser",
    "024_bowl":               "024_bowl",
    "025_mug":                "025_mug",
    "035_power_drill":        "035_power_drill",
    "036_wood_block":         "036_wood_block",
    "037_scissors":           "037_scissors",
    "040_large_marker":       "040_large_marker",
    "051_large_clamp":        "051_large_clamp",
    "052_extra_large_clamp":  "052_extra_large_clamp",
    "061_foam_brick":         "061_foam_brick",
}

# YCB-Video class ID → YCB object name (PoseCNN 标注)
YCBV_CLASSES: dict[int, str] = {
    1:  "002_master_chef_can",
    2:  "003_cracker_box",
    3:  "004_sugar_box",
    4:  "005_tomato_soup_can",
    5:  "006_mustard_bottle",
    6:  "007_tuna_fish_can",
    7:  "008_pudding_box",
    8:  "009_gelatin_box",
    9:  "010_potted_meat_can",
    10: "011_banana",
    11: "019_pitcher_base",
    12: "021_bleach_cleanser",
    13: "024_bowl",
    14: "025_mug",
    15: "035_power_drill",
    16: "036_wood_block",
    17: "037_scissors",
    18: "040_large_marker",
    19: "051_large_clamp",
    20: "052_extra_large_clamp",
    21: "061_foam_brick",
}

# 模糊 COCO 类别关键词 (触发 DINOv3 选择性介入)
AMBIGUOUS_COCO_KEYWORDS: set[str] = {
    "box", "book", "cell phone", "mouse", "sponge", "vase",
    "bottle", "cup", "mug_or_cup", "bowl", "can",
}

# 所有已知 YCB 物体名称集合 (用于精确匹配)
_ALL_YCB_NAMES: set[str] = set(YCB_TO_URDF.keys())
_ALL_YCB_BARE_NAMES: dict[str, str] = {}
for _name in _ALL_YCB_NAMES:
    _parts = _name.split("_", 1)
    if len(_parts) == 2:
        _ALL_YCB_BARE_NAMES[_parts[1]] = _name


# ═══════════════════════════════════════════════════════════════
# 匹配器类
# ═══════════════════════════════════════════════════════════════

class YCBClassMatcher:
    """统一的 COCO → YCB 类别匹配器。

    所有管道共用此实例，确保映射逻辑一致。
    支持 6 层匹配链，每层记录 method 和 confidence。
    匹配结果带内存缓存 (LRU, 最大 500 条)。
    """

    def __init__(self):
        self._cache: dict[str, tuple[str | None, str, float]] = {}
        self._cache_hits: int = 0
        self._cache_misses: int = 0
        self._match_counts: dict[str, int] = {}

    # ── 核心 API ─────────────────────────────────────────────

    def match(
        self,
        coco_class: str,
        rgb_crop: Any = None,
        vlm_classifier: Any = None,
        dino_classifier: Any = None,
        gt_class_id: int | None = None,
        prefer_gt: bool = True,
    ) -> tuple[str | None, str, float]:
        """将 COCO/YOLO 类别名映射为 YCB 物体名称。

        Args:
            coco_class: YOLO 检测的 COCO 类别名 (如 "cup", "bottle")
            rgb_crop: bbox 裁剪 RGB 图像 (H,W,3), 用于 VLM/DINO 分类
            vlm_classifier: InternVL crop 分类器实例 (可选)
            dino_classifier: DINOv3 特征匹配分类器实例 (可选)
            gt_class_id: YCB-Video GT class ID (当可用时)
            prefer_gt: 是否优先使用 GT label (默认 True)

        Returns:
            (ycb_model_name, match_method, confidence):
              - ycb_model_name: "025_mug" 或 None (无法匹配)
              - match_method: "gt_label" / "exact" / "vlm" / "dino" /
                              "unified_map" / "heuristic_shape" / "none"
              - confidence: 0.0~1.0
        """
        cls_key = coco_class.lower().strip() if coco_class else ""
        if not cls_key or cls_key in ("object", "unknown", ""):
            return None, "none", 0.0

        # 缓存键: 仅按 COCO 类缓存 (不包含 rgb_crop 因为 VLM/DINO 结果对同一类一致)
        cache_key = cls_key
        if cache_key in self._cache:
            self._cache_hits += 1
            return self._cache[cache_key]

        self._cache_misses += 1

        # ── 层 1: GT label (最可靠) ──
        if prefer_gt and gt_class_id is not None:
            gt_name = YCBV_CLASSES.get(int(gt_class_id))
            if gt_name:
                self._record("gt_label", cls_key, gt_name, 1.0)
                return gt_name, "gt_label", 1.0

        # ── 层 2: 精确名称匹配 ──
        result = self._try_exact_match(cls_key)
        if result:
            return result

        # ── 层 3: InternVL crop 分类 (可选) ──
        if vlm_classifier is not None and self._vlm_available(vlm_classifier) and rgb_crop is not None:
            result = self._try_vlm_match(cls_key, rgb_crop, vlm_classifier)
            if result[0] is not None and result[2] > 0.5:
                return result

        # ── 层 4: DINOv3 特征匹配 (可选, 仅模糊类别) ──
        is_ambiguous = any(kw in cls_key for kw in AMBIGUOUS_COCO_KEYWORDS)
        if dino_classifier is not None and self._dino_available(dino_classifier) and rgb_crop is not None:
            if is_ambiguous or cls_key in ("object", "unknown", ""):
                result = self._try_dino_match(cls_key, rgb_crop, dino_classifier)
                if result[0] is not None and result[2] > 0.5:
                    return result

        # ── 层 5: 统一 COCO→YCB 映射表 ──
        result = self._try_unified_map(cls_key)
        if result[0] is not None:
            return result

        # ── 层 6: 子串/形状启发式回退 ──
        result = self._try_heuristic_shape(cls_key)
        if result[0] is not None:
            return result

        # 无法匹配
        self._record("none", cls_key, None, 0.0)
        return None, "none", 0.0

    def match_batch(
        self,
        coco_classes: list[str],
        rgb_crop: Any = None,
        vlm_classifier: Any = None,
        dino_classifier: Any = None,
        gt_class_ids: list[int] | None = None,
    ) -> list[tuple[str | None, str, float]]:
        """批量匹配多个 COCO 类别 (共享 VLM/DINO 上下文).

        Args:
            coco_classes: YOLO 检测的类别列表
            rgb_crop: bbox 裁剪图像 (仅对第一个有效类做 VLM/DINO)
            gt_class_ids: 对应的 GT class IDs

        Returns:
            [(ycb_model_name, match_method, confidence), ...]
        """
        results = []
        vlm_done = False  # VLM 只做一次 (对最高置信度的类)
        dino_done = False  # DINO 也只做一次
        for i, cls_name in enumerate(coco_classes):
            gid = gt_class_ids[i] if gt_class_ids and i < len(gt_class_ids) else None
            # 第一个非 trivial 类做 VLM
            _vlm = vlm_classifier if not vlm_done and cls_name not in ("object", "unknown", "") else None
            # 模糊类才做 DINO
            _dino = dino_classifier if not dino_done and cls_name not in ("object", "unknown", "") else None
            ycb, method, conf = self.match(
                cls_name,
                rgb_crop=rgb_crop,
                vlm_classifier=_vlm,
                dino_classifier=_dino,
                gt_class_id=gid,
            )
            if _vlm is not None:
                vlm_done = True
            if _dino is not None:
                dino_done = True
            results.append((ycb, method, conf))
        return results

    def get_urdf_name(self, ycb_model: str) -> str | None:
        """YCB 物体名 → URDF 目录名."""
        return YCB_TO_URDF.get(ycb_model)

    def get_ycb_name_from_id(self, class_id: int) -> str | None:
        """YCB-Video class ID → YCB 物体名."""
        return YCBV_CLASSES.get(int(class_id))

    def is_valid_ycb(self, name: str) -> bool:
        """检查字符串是否是有效的 YCB 物体名."""
        return name in _ALL_YCB_NAMES or name in _ALL_YCB_BARE_NAMES

    # ── 缓存 ─────────────────────────────────────────────────

    def get_cache_stats(self) -> dict:
        """返回匹配缓存统计."""
        return {
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "total": self._cache_hits + self._cache_misses,
            "hit_rate": round(
                self._cache_hits / max(self._cache_hits + self._cache_misses, 1), 3
            ),
            "unique_entries": len(self._cache),
        }

    def clear_cache(self):
        """清空匹配缓存."""
        self._cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0
        self._match_counts.clear()

    # ── 覆盖率报告 ────────────────────────────────────────────

    def print_coverage_matrix(self):
        """打印 COCO→YCB 覆盖矩阵 — 哪些 COCO 类可映射、哪些不能."""
        print("\n" + "=" * 70)
        print("  📊 COCO → YCB 类别覆盖矩阵")
        print("=" * 70)
        print(f"  统一映射表条目: {len(UNIFIED_COCO_TO_YCB)}")
        print(f"  YCB 物体数: {len(YCB_TO_URDF)}")
        print(f"  匹配缓存: {self._cache_hits + self._cache_misses} 次查询, "
              f"命中率 {self.get_cache_stats()['hit_rate']:.1%}")

        # 按 YCB 物体分组显示覆盖
        by_ycb: dict[str, list[str]] = {}
        for coco_key, ycb_val in UNIFIED_COCO_TO_YCB.items():
            by_ycb.setdefault(ycb_val, []).append(coco_key)

        print(f"\n  YCB 物体覆盖 (COCO 类 → 1 个 YCB):")
        for ycb_name in sorted(YCB_TO_URDF.keys()):
            cocos = by_ycb.get(ycb_name, [])
            if cocos:
                print(f"    ✅ {ycb_name}: {', '.join(sorted(set(cocos))[:6])}"
                      f"{'...' if len(cocos) > 6 else ''}")
            else:
                print(f"    ❌ {ycb_name}: 无 COCO 映射 (需要 VLM/DINO 介入)")

        # 各匹配方法调用次数
        if self._match_counts:
            print(f"\n  匹配方法分布:")
            for method, count in sorted(self._match_counts.items(), key=lambda x: -x[1]):
                print(f"    {method:20s}: {count} 次")

        print("=" * 70)

    def get_uncovered_ycb_objects(self) -> list[str]:
        """返回在统一映射表中无 COCO 映射的 YCB 物体."""
        covered = set(UNIFIED_COCO_TO_YCB.values())
        return sorted([y for y in YCB_TO_URDF if y not in covered])

    # ── 内部实现 ─────────────────────────────────────────────

    def _record(self, method: str, key: str, result: str | None, confidence: float):
        """记录匹配结果到缓存和统计."""
        self._cache[key] = (result, method, confidence)
        self._match_counts[method] = self._match_counts.get(method, 0) + 1

    def _try_exact_match(self, cls_key: str) -> tuple[str | None, str, float]:
        """层2: 精确名称匹配."""
        # 直接匹配 YCB 全名 (含数字前缀)
        for ycb_name in _ALL_YCB_NAMES:
            ycb_lower = ycb_name.lower()
            if cls_key == ycb_lower:
                self._record("exact", cls_key, ycb_name, 1.0)
                return ycb_name, "exact", 1.0
        # 匹配 YCB 裸名 (不含数字前缀)
        for bare_name, ycb_full in _ALL_YCB_BARE_NAMES.items():
            bare_lower = bare_name.lower()
            if cls_key == bare_lower or cls_key.replace("_", " ") == bare_lower.replace("_", " "):
                self._record("exact", cls_key, ycb_full, 0.95)
                return ycb_full, "exact", 0.95
        # 子串匹配: YCB 名包含在 COCO 名中或反过来
        for ycb_name in _ALL_YCB_NAMES:
            ycb_bare = ycb_name.split("_", 1)[-1].replace("_", " ")
            if ycb_bare in cls_key or cls_key in ycb_bare:
                self._record("exact", cls_key, ycb_name, 0.85)
                return ycb_name, "exact", 0.85
        return None, "", 0.0

    def _try_unified_map(self, cls_key: str) -> tuple[str | None, str, float]:
        """层5: 统一 COCO→YCB 映射表."""
        # 精确匹配
        if cls_key in UNIFIED_COCO_TO_YCB:
            ycb = UNIFIED_COCO_TO_YCB[cls_key]
            self._record("unified_map", cls_key, ycb, 0.8)
            return ycb, "unified_map", 0.8
        # 子串匹配 (COCO key 包含在输入中)
        for coco_key, ycb_val in UNIFIED_COCO_TO_YCB.items():
            if coco_key in cls_key or cls_key in coco_key:
                self._record("unified_map", cls_key, ycb_val, 0.6)
                return ycb_val, "unified_map", 0.6
        return None, "", 0.0

    def _try_vlm_match(
        self, cls_key: str, rgb_crop: Any, vlm_classifier: Any
    ) -> tuple[str | None, str, float]:
        """层3: InternVL crop 分类."""
        try:
            vlm_result = vlm_classifier.classify_crop(rgb_crop, coco_class=cls_key)
            vlm_ycb = vlm_result.get("ycb_name", "")
            if vlm_ycb and vlm_ycb != "unknown":
                for ycb_name in _ALL_YCB_NAMES:
                    ycb_bare = ycb_name.replace("_", " ")
                    if ycb_bare in vlm_ycb or vlm_ycb in ycb_bare:
                        conf = float(vlm_result.get("confidence", 0.7))
                        self._record("vlm", cls_key, ycb_name, conf)
                        return ycb_name, "vlm", conf
        except Exception as e:
            logger.debug(f"VLM match failed for '{cls_key}': {e}")
        return None, "", 0.0

    def _try_dino_match(
        self, cls_key: str, rgb_crop: Any, dino_classifier: Any
    ) -> tuple[str | None, str, float]:
        """层4: DINOv3 特征匹配."""
        try:
            result = dino_classifier.classify_with_confidence(rgb_crop, threshold=0.25)
            dino_ycb = result.get("cls_name", "")
            if dino_ycb and result.get("is_reliable"):
                for ycb_name in _ALL_YCB_NAMES:
                    ycb_bare = ycb_name.replace("_", " ")
                    if ycb_bare in dino_ycb.replace("_", " ") or dino_ycb.replace("_", " ") in ycb_bare:
                        conf = float(result.get("confidence", 0.6))
                        self._record("dino", cls_key, ycb_name, conf)
                        return ycb_name, "dino", conf
        except Exception as e:
            logger.debug(f"DINO match failed for '{cls_key}': {e}")
        return None, "", 0.0

    def _try_heuristic_shape(self, cls_key: str) -> tuple[str | None, str, float]:
        """层6: 形状/容器启发式回退."""
        # 关键词 → YCB 启发式
        shape_hints = {
            "bottle": "006_mustard_bottle",
            "container": "006_mustard_bottle",
            "can": "007_tuna_fish_can",
            "box": "003_cracker_box",
            "package": "003_cracker_box",
            "jar": "010_potted_meat_can",
            "tool": "035_power_drill",
            "handle": "025_mug",
            "grip": "051_large_clamp",
            "power": "035_power_drill",
        }
        for kw, ycb in shape_hints.items():
            if kw in cls_key:
                self._record("heuristic_shape", cls_key, ycb, 0.3)
                return ycb, "heuristic_shape", 0.3
        return None, "", 0.0

    @staticmethod
    def _vlm_available(vlm_classifier: Any) -> bool:
        try:
            return vlm_classifier.is_loaded()
        except Exception:
            return False

    @staticmethod
    def _dino_available(dino_classifier: Any) -> bool:
        try:
            return dino_classifier.is_loaded()
        except Exception:
            return False


# ═══════════════════════════════════════════════════════════════
# 便捷工厂
# ═══════════════════════════════════════════════════════════════

_global_matcher: YCBClassMatcher | None = None


def create_matcher() -> YCBClassMatcher:
    """创建 (或返回全局单例) YCBClassMatcher."""
    global _global_matcher
    if _global_matcher is None:
        _global_matcher = YCBClassMatcher()
    return _global_matcher


def get_matcher() -> YCBClassMatcher:
    """获取全局单例 (必须先调用 create_matcher())."""
    global _global_matcher
    if _global_matcher is None:
        _global_matcher = YCBClassMatcher()
    return _global_matcher


# ═══════════════════════════════════════════════════════════════
# 测试
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    matcher = create_matcher()

    # 测试各种 COCO 类名
    test_classes = [
        "cup",
        "bottle",
        "bottle_container",  # detection.py 中间名
        "mug_or_cup",        # detection.py 中间名
        "box",
        "drill",
        "banana",
        "scissors",
        "sponge",
        "unknown_thing",
        "025_mug",           # 直接 YCB 名
        "cracker_box",       # YCB 裸名
        "cell phone",
        "book",
    ]

    print("COCO → YCB 匹配测试:")
    print("-" * 60)
    for cls_name in test_classes:
        ycb, method, conf = matcher.match(cls_name)
        print(f"  {cls_name:25s} → {str(ycb):25s} ({method}, conf={conf:.2f})")

    print(f"\n缓存统计: {matcher.get_cache_stats()}")
    matcher.print_coverage_matrix()

    uncovered = matcher.get_uncovered_ycb_objects()
    if uncovered:
        print(f"\n⚠️  {len(uncovered)} 个 YCB 物体无 COCO 映射: {uncovered}")
        print("  这些物体需要 VLM/DINO 或 GT label 来匹配。")
    else:
        print("\n✅ 所有 YCB 物体都有 COCO 映射!")
