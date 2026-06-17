#!/usr/bin/env python3
"""
COCO → YCB 类别映射模块 (v1)

从 run_hybrid_pipeline.py 抽取，统一 COCO 检测类别到 YCB 物体模型的映射。
供所有管道入口复用，避免硬编码分散。

P2-4: 原先 run_hybrid_pipeline.py:23-60 硬编码 COCO_TO_YCB 字典，
现已抽取为独立模块。

用法:
    from data_utils.coco_ycb_mapping import COCO_TO_YCB, map_coco_to_ycb
    ycb_model = map_coco_to_ycb("cup")  # → "025_mug"
"""

from __future__ import annotations

# ── 核心映射表: COCO class name → YCB model name ────────────
# 注意: 这是一个近似映射，不同场景/数据集需要验证准确性。
# 对于关键应用，推荐使用 InternVL 或 DINOv3 进行更精确的分类。

COCO_TO_YCB: dict[str, str] = {
    # 容器类
    "bottle": "006_mustard_bottle",
    "wine glass": "006_mustard_bottle",
    "cup": "025_mug",
    "bowl": "024_bowl",
    "vase": "019_pitcher_base",
    "can": "007_tuna_fish_can",
    "pitcher": "019_pitcher_base",

    # 食品类
    "banana": "011_banana",
    "apple": "013_apple",
    "orange": "017_orange",

    # 盒/书类
    "book": "003_cracker_box",
    "box": "003_cracker_box",
    "remote": "003_cracker_box",
    "cell phone": "004_sugar_box",
    "mouse": "003_cracker_box",

    # 工具类
    "drill": "035_power_drill",
    "screwdriver": "040_large_marker",
    "hammer": "035_power_drill",
    "scissors": "051_large_clamp",
    "knife": "051_large_clamp",
    "fork": "051_large_clamp",
    "spoon": "051_large_clamp",

    # 其他
    "sponge": "026_sponge",
    "marker": "040_large_marker",
    "pen": "040_large_marker",
    "potted plant": "010_potted_meat_can",
    "teddy bear": "026_sponge",
    "hair drier": "035_power_drill",
    "toothbrush": "040_large_marker",

    # 自定义检测类别 (detection.py 的输出)
    "clamp_like": "051_large_clamp",
    "box_like": "003_cracker_box",
    "bottle_container": "006_mustard_bottle",
    "mug_or_cup": "025_mug",
    "pitcher_base": "019_pitcher_base",
}


def map_coco_to_ycb(coco_class: str) -> str | None:
    """将 COCO 检测类别映射到 YCB 模型名称。

    先精确匹配，再尝试子串匹配。

    Args:
        coco_class: COCO 类别名称，如 "cup", "bottle", "mug_or_cup"

    Returns:
        YCB 模型名（如 "025_mug"），或 None 如果无法映射
    """
    if not coco_class:
        return None

    cls_lower = coco_class.lower().strip()

    # 1. 精确匹配
    if cls_lower in COCO_TO_YCB:
        return COCO_TO_YCB[cls_lower]

    # 2. 部分匹配（COCO key 包含在输入中，或输入包含在 COCO key 中）
    for coco_key, ycb_val in COCO_TO_YCB.items():
        if coco_key in cls_lower or cls_lower in coco_key:
            return ycb_val

    return None


def get_all_ycb_models() -> set[str]:
    """返回所有可映射到的 YCB 模型名称集合."""
    return set(COCO_TO_YCB.values())


def invert_mapping() -> dict[str, list[str]]:
    """生成反向映射: YCB model → list of COCO classes."""
    inverted: dict[str, list[str]] = {}
    for coco_cls, ycb_model in COCO_TO_YCB.items():
        inverted.setdefault(ycb_model, []).append(coco_cls)
    return inverted


# ── 测试 ────────────────────────────────────────────────────
if __name__ == "__main__":
    test_classes = ["cup", "bottle", "drill", "banana", "unknown_thing", "mug_or_cup"]
    for cls_name in test_classes:
        result = map_coco_to_ycb(cls_name)
        print(f"  '{cls_name}' → {result}")

    print(f"\n  共 {len(COCO_TO_YCB)} 条映射, {len(get_all_ycb_models())} 个 YCB 模型")
    print(f"  反向映射示例:")
    inverted = invert_mapping()
    for ycb, cocos in sorted(inverted.items())[:5]:
        print(f"    {ycb}: {cocos}")
