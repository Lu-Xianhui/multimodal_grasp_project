#!/usr/bin/env python3
"""
InternVL-based Crop Classifier v1 — COCO→YCB 视觉语义桥接

YOLO (COCO训练) 检测到 "remote"/"keyboard" 等非YCB物体后,
用 InternVL 对检测框内的图像crop做二次分类, 映射到正确的 YCB 类别。

用法:
    from perception.vlm_classifier import VLMClassifier
    vlm = VLMClassifier(model_path="/root/multimodal_grasp/pretrained/InternVL3_5-8B")
    ycb_name = vlm.classify_crop(rgb_crop, candidates=["gelatin_box","foam_brick","mug","cracker_box"])
    # → "gelatin_box"
"""

from __future__ import annotations

import gc, os, re
import numpy as np, torch
from PIL import Image
from typing import Any


# ── YCB 候选列表 ─────────────────────────────────────────────────
YCB_CANDIDATE_NAMES = [
    "master_chef_can", "cracker_box", "sugar_box",
    "tomato_soup_can", "mustard_bottle", "tuna_fish_can",
    "pudding_box", "gelatin_box", "potted_meat_can",
    "banana", "pitcher_base", "bleach_cleanser",
    "bowl", "mug", "power_drill",
    "wood_block", "scissors", "large_marker",
    "large_clamp", "extra_large_clamp", "foam_brick",
]

# COCO class → likely YCB candidates (减少 InternVL 搜索空间)
COCO_TO_YCB_CANDIDATES = {
    "remote":       ["gelatin_box", "cracker_box", "pudding_box", "foam_brick"],
    "keyboard":     ["gelatin_box", "cracker_box", "foam_brick", "wood_block"],
    "book":         ["cracker_box", "sugar_box", "gelatin_box", "pudding_box"],
    "cell phone":   ["cracker_box", "gelatin_box", "foam_brick"],
    "mouse":        ["gelatin_box", "foam_brick", "cracker_box"],
    "car":          ["cracker_box", "gelatin_box", "foam_brick"],
    "box":          ["cracker_box", "sugar_box", "gelatin_box", "pudding_box", "foam_brick"],
    "box_like":     ["cracker_box", "sugar_box", "gelatin_box", "pudding_box", "foam_brick"],
    "bottle":       ["mustard_bottle", "bleach_cleanser", "tomato_soup_can"],
    "cup":          ["mug", "bowl", "pitcher_base"],
    "mug_or_cup":   ["mug", "bowl", "pitcher_base"],
    "bowl":         ["bowl", "mug"],
    "vase":         ["pitcher_base", "bleach_cleanser", "mustard_bottle"],
    "banana":       ["banana", "large_marker"],
    "apple":        ["foam_brick", "potted_meat_can"],
    "orange":       ["foam_brick", "potted_meat_can"],
    "sponge":       ["foam_brick", "gelatin_box"],
    "scissors":     ["scissors", "large_clamp", "extra_large_clamp"],
    "sports ball":  ["foam_brick", "potted_meat_can"],
    "teddy bear":   ["foam_brick"],
}


def _to_pil(rgb_img: Any) -> Image.Image:
    """统一转 PIL Image."""
    if isinstance(rgb_img, Image.Image):
        return rgb_img.convert("RGB")
    if isinstance(rgb_img, np.ndarray):
        return Image.fromarray(rgb_img.astype(np.uint8)).convert("RGB")
    raise TypeError(f"Unsupported image type: {type(rgb_img)}")


class VLMClassifier:
    """使用 InternVL 对图像 crop 做 YCB 物体分类."""

    def __init__(self, model_path: str = None, device: str = "auto"):
        self.model_path = model_path or os.environ.get("INTERNVL_MODEL_DIR") or ""
        if not self.model_path:
            from data_utils.path_resolver import resolve
            self.model_path = resolve.internvl_model_dir()
        self.model = None
        self.tokenizer = None
        self._loaded = False

        if device == "auto":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

    # ── 模型加载 ──────────────────────────────────────────────────

    def load(self):
        """加载 InternVL 模型 (复用已有的 pretrained 目录)."""
        if self._loaded:
            return

        from transformers import AutoModel, AutoTokenizer
        from transformers.modeling_utils import PreTrainedModel

        # Fix: Transformers 5.x 兼容性 — InternVL 需要这个属性
        if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
            PreTrainedModel.all_tied_weights_keys = {}

        print(f"[VLM Classifier] 加载 InternVL: {self.model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True, use_fast=False
        )
        self.model = AutoModel.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        ).to(self.device).eval()
        self._loaded = True
        print(f"[VLM Classifier] 加载完成 (device={self.device})")

    def unload(self):
        """释放显存."""
        self.model = None
        self.tokenizer = None
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def is_loaded(self) -> bool:
        return self._loaded and self.model is not None

    # ── 核心: Crop 分类 ──────────────────────────────────────────

    def classify_crop(self, rgb_crop: np.ndarray | Image.Image,
                      candidates: list[str] = None,
                      coco_class: str = None,
                      max_new_tokens: int = 64) -> dict:
        """对图像 crop 做 YCB 物体分类。

        Args:
            rgb_crop: RGB 图像 crop (H,W,3) numpy 或 PIL Image
            candidates: YCB 候选名称列表 (None→使用全部21类)
            coco_class: YOLO 检测的 COCO 类名, 用于缩小搜索空间
            max_new_tokens: 生成 token 数上限

        Returns:
            dict: {ycb_name, confidence, raw_response, source}
        """
        if not self.is_loaded():
            return self._fallback_classify(coco_class)

        # 1. 确定候选列表
        if candidates is None and coco_class is not None:
            candidates = COCO_TO_YCB_CANDIDATES.get(coco_class, YCB_CANDIDATE_NAMES)
        if candidates is None:
            candidates = YCB_CANDIDATE_NAMES

        # 2. 构建 prompt
        cand_str = ", ".join(candidates[:8])  # 限制候选数避免prompt过长
        if len(candidates) > 8:
            cand_str += f", ... ({len(candidates)} total)"

        coco_hint = f"(YOLO detected this as '{coco_class}') " if coco_class else ""

        prompt = (
            f"<image>\n"
            f"Look at the object in this image crop. {coco_hint}"
            f"Which YCB object is it? Choose from: [{cand_str}].\n"
            f"Answer with ONLY the object name from the list. Nothing else."
        )

        # 3. 推理
        try:
            image = _to_pil(rgb_crop)
            pixel_values = self._preprocess_image(image)

            response = self.model.chat(
                self.tokenizer,
                pixel_values,
                prompt,
                generation_config=dict(max_new_tokens=max_new_tokens, do_sample=False),
            )

            # 4. 解析响应
            ycb_name = self._parse_response(response, candidates)
            confidence = self._estimate_confidence(response, ycb_name)

            return {
                "ycb_name": ycb_name,
                "confidence": confidence,
                "raw_response": response.strip() if response else "",
                "source": "internvl_crop",
                "coco_original": coco_class,
            }

        except Exception as e:
            print(f"  [VLM Classifier] 推理失败: {e}")
            return self._fallback_classify(coco_class)

    def _preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """InternVL 图像预处理 — 确保 dtype 与模型一致."""
        import torchvision.transforms as T
        from torchvision.transforms.functional import InterpolationMode

        transform = T.Compose([
            T.Lambda(lambda img: img.convert("RGB")),
            T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        tensor = transform(image).unsqueeze(0)
        # 匹配模型 dtype (bfloat16)
        if self.model is not None:
            model_dtype = next(self.model.parameters()).dtype
            tensor = tensor.to(device=self.device, dtype=model_dtype)
        else:
            tensor = tensor.to(self.device)
        return tensor

    def _parse_response(self, response: str, candidates: list[str]) -> str:
        """从 InternVL 响应中提取最匹配的 YCB 名称."""
        if not response:
            return candidates[0] if candidates else "unknown"

        resp_lower = response.strip().lower().rstrip(".")

        # 精确匹配
        for cand in candidates:
            if cand.lower() == resp_lower:
                return cand

        # 子串匹配 (优先长名)
        for cand in sorted(candidates, key=len, reverse=True):
            cand_short = cand.replace("_", " ")
            if cand_short in resp_lower or resp_lower in cand_short:
                return cand

        # 词匹配
        for cand in candidates:
            parts = cand.split("_")
            if all(p in resp_lower for p in parts):
                return cand

        return candidates[0] if candidates else "unknown"

    def _estimate_confidence(self, response: str, matched_name: str) -> float:
        """启发式置信度估计."""
        if not response or matched_name == "unknown":
            return 0.3
        resp_lower = response.lower()
        # 精确匹配 → 高置信度
        if matched_name.lower() == resp_lower.strip().rstrip("."):
            return 0.9
        # 子串匹配 → 中置信度
        if matched_name.replace("_", " ") in resp_lower:
            return 0.7
        return 0.5

    def _fallback_classify(self, coco_class: str = None) -> dict:
        """回退: 用 COCO→YCB 映射表."""
        if coco_class is None:
            return {"ycb_name": "unknown", "confidence": 0.0,
                    "raw_response": "", "source": "fallback", "coco_original": None}

        candidates = COCO_TO_YCB_CANDIDATES.get(coco_class, YCB_CANDIDATE_NAMES)
        return {
            "ycb_name": candidates[0] if candidates else "unknown",
            "confidence": 0.35,
            "raw_response": "",
            "source": "coco_hint_fallback",
            "coco_original": coco_class,
        }

    def batch_classify(self, crops_and_classes: list[tuple[np.ndarray, str]],
                       candidates_per_crop: list[list[str]] = None) -> list[dict]:
        """批量分类 (逐个处理, 避免 OOM)."""
        results = []
        for i, (crop, coco_cls) in enumerate(crops_and_classes):
            cands = candidates_per_crop[i] if candidates_per_crop else None
            results.append(self.classify_crop(crop, candidates=cands, coco_class=coco_cls))
        return results


# ── 便捷函数 ────────────────────────────────────────────────────

def create_vlm_classifier(model_path: str = None, device: str = "auto",
                          lazy: bool = True) -> VLMClassifier:
    """创建 VLM 分类器 (默认延迟加载)."""
    vlm = VLMClassifier(model_path=model_path, device=device)
    if not lazy:
        vlm.load()
    return vlm


# ── 测试 ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    vlm = create_vlm_classifier(lazy=False)
    # 用随机图像测试
    fake_crop = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
    result = vlm.classify_crop(fake_crop, coco_class="remote")
    print(f"分类结果: {result['ycb_name']} (conf={result['confidence']:.2f}, source={result['source']})")
    vlm.unload()
    print("测试完成")
