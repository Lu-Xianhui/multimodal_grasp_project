import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


class Segmentor:
    """实例分割器，默认使用本地官方 SAM 3 predictor，保留 Ultralytics SAM 3 作为备用。"""

    def __init__(self, model_type="sam3", device="cuda", model_path=None):
        self.device = device
        self.model = None
        self.processor = None
        self.model_type = model_type
        self.backend = None
        self.sam_backend = os.environ.get("SAM3_BACKEND", "official").strip().lower()
        self.sam_imgsz = int(os.environ.get("SAM3_IMGSZ", "1008"))
        self.sam_conf = float(os.environ.get("SAM3_CONF", "0.10"))
        self.mask_threshold = float(os.environ.get("SAM3_MASK_THRESHOLD", "0.0"))
        self.prompt_pad = float(os.environ.get("SAM3_PROMPT_PAD", "0.0"))
        self.use_text_prompt = os.environ.get("SAM3_USE_TEXT_PROMPT", "1").strip().lower() not in {"0", "false", "no"}
        self.use_box_prompt = os.environ.get("SAM3_USE_BOX_PROMPT", "1").strip().lower() not in {"0", "false", "no"}
        self._load_model(model_path)

    def _repo_root(self):
        return Path(__file__).resolve().parents[2]

    def _load_model(self, model_path=None):
        """加载分割模型。sam3 默认走官方 sam3-main predictor。"""
        if self.model_type == "sam3":
            if self.sam_backend in {"official", "official_sam3", "sam3_official", "sam3"}:
                try:
                    self._load_official_sam3(model_path)
                    return
                except Exception as e:
                    print(f"官方 SAM 3 加载失败: {e}，回退到 Ultralytics SAM 3 wrapper...")
            self._load_ultralytics_sam3(model_path)
        elif self.model_type == "sam2":
            self._load_sam2_fallback()
        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")

    def _find_sam3_checkpoint(self, model_path=None):
        """查找本地 sam3.pt（SAM 3.0）；不主动联网下载。"""
        repo_root = self._repo_root()
        candidates = []
        for value in [model_path, os.environ.get("SAM3_CHECKPOINT"), os.environ.get("SAM3_MODEL")]:
            if value:
                candidates.append(Path(value))

        for base in [repo_root, Path.cwd(), repo_root.parent]:
            candidates.extend(
                [
                    base / "multimodal_grasping" / "models" / "sam3.pt",
                    base / "models" / "sam3.pt",
                    base / "multimodal_grasping" / "models" / "sam3_hiera_large.pt",
                    base / "models" / "sam3_hiera_large.pt",
                ]
            )

        for candidate in candidates:
            candidate = candidate.expanduser()
            if candidate.exists():
                return str(candidate.resolve())
            if not candidate.is_absolute():
                repo_relative = (repo_root / candidate).resolve()
                if repo_relative.exists():
                    return str(repo_relative)
        return None

    def _find_official_sam3_root(self):
        """查找官方 SAM 3 源码目录，各预训练模型/sam3-main。"""
        repo_root = self._repo_root()
        candidates = []
        env_root = os.environ.get("SAM3_OFFICIAL_ROOT")
        if env_root:
            candidates.append(Path(env_root))
        candidates.extend(
            [
                repo_root / "pretrained" / "sam3-main",
                repo_root.parent / "pretrained" / "sam3-main",
                Path.cwd() / "pretrained" / "sam3-main",
                repo_root / "各预训练模型" / "sam3-main",
                repo_root.parent / "各预训练模型" / "sam3-main",
                Path.cwd() / "各预训练模型" / "sam3-main",
            ]
        )
        for candidate in candidates:
            candidate = candidate.expanduser()
            if (candidate / "sam3" / "model_builder.py").exists():
                return str(candidate.resolve())
        return None

    def _load_official_sam3(self, model_path=None):
        """加载 Meta/官方 SAM 3 predictor。"""
        official_root = self._find_official_sam3_root()
        if official_root is None:
            raise FileNotFoundError("找不到官方 SAM 3 源码目录：各预训练模型/sam3-main")

        checkpoint = self._find_sam3_checkpoint(model_path)
        if checkpoint is None:
            raise FileNotFoundError("找不到 SAM 3 权重：multimodal_grasping/models/sam3.pt")

        if official_root not in sys.path:
            sys.path.insert(0, official_root)

        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.model = build_sam3_image_model(
            checkpoint_path=checkpoint,
            load_from_HF=False,
            enable_inst_interactivity=True,
            device=self.device,
            eval_mode=True,
        )
        self._apply_official_sam3_checkpoint_remap(checkpoint)
        self.processor = Sam3Processor(self.model, confidence_threshold=self.sam_conf, device=self.device)
        self.backend = "official_sam3"
        print(
            "SAM3 params: "
            f"backend=official, conf={self.sam_conf}, mask_threshold={self.mask_threshold}, "
            f"prompt_pad={self.prompt_pad}, use_text={self.use_text_prompt}, use_box={self.use_box_prompt}"
        )
        print(f"SAM 3 模型加载成功 (official sam3-main): {checkpoint}")

    def _apply_official_sam3_checkpoint_remap(self, checkpoint_path):
        """Fill official SAM3 interactive modules from tracker.* checkpoint keys."""
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            return
        try:
            ckpt = torch.load(checkpoint_path, map_location="cpu")
            state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            if hasattr(state, "state_dict"):
                state = state.state_dict()
            target_state = self.model.state_dict()
            remapped = {}
            stats = {}

            def add(src_key, dst_key, group):
                if src_key not in state or dst_key not in target_state:
                    return
                src_tensor = state[src_key]
                if tuple(src_tensor.shape) != tuple(target_state[dst_key].shape):
                    return
                remapped[dst_key] = src_tensor
                stats[group] = stats.get(group, 0) + 1

            prefix_pairs = [
                (
                    "tracker.model.interactive_sam_prompt_encoder.",
                    "inst_interactive_predictor.model.sam_prompt_encoder.",
                    "sam_prompt_encoder",
                ),
                (
                    "tracker.model.interactive_sam_mask_decoder.",
                    "inst_interactive_predictor.model.sam_mask_decoder.",
                    "sam_mask_decoder",
                ),
                (
                    "tracker.model.maskmem_backbone.",
                    "inst_interactive_predictor.model.maskmem_backbone.",
                    "maskmem_backbone",
                ),
                (
                    "tracker.model.transformer.encoder.",
                    "inst_interactive_predictor.model.transformer.encoder.",
                    "transformer_encoder_direct",
                ),
            ]
            for src_prefix, dst_prefix, group in prefix_pairs:
                for src_key in state:
                    if src_key.startswith(src_prefix):
                        add(src_key, dst_prefix + src_key[len(src_prefix) :], group)

            encoder_prefix = "tracker.model.transformer.encoder."
            attention_name_map = {
                "self_attn_q_proj.": "self_attn.q_proj.",
                "self_attn_k_proj.": "self_attn.k_proj.",
                "self_attn_v_proj.": "self_attn.v_proj.",
                "self_attn_out_proj.": "self_attn.out_proj.",
                "cross_attn_q_proj.": "cross_attn_image.q_proj.",
                "cross_attn_k_proj.": "cross_attn_image.k_proj.",
                "cross_attn_v_proj.": "cross_attn_image.v_proj.",
                "cross_attn_out_proj.": "cross_attn_image.out_proj.",
            }
            for src_key in state:
                if not src_key.startswith(encoder_prefix):
                    continue
                suffix = src_key[len(encoder_prefix) :]
                for src_part, dst_part in attention_name_map.items():
                    if src_part in suffix:
                        add(
                            src_key,
                            "inst_interactive_predictor.model.transformer.encoder."
                            + suffix.replace(src_part, dst_part),
                            "transformer_encoder_attn",
                        )

            if remapped:
                self.model.load_state_dict(remapped, strict=False)
            print(f"Official SAM3 checkpoint remap loaded {len(remapped)} keys: {stats}")
        except Exception as e:
            print(f"Official SAM3 checkpoint remap failed: {e}")

    def _load_ultralytics_sam3(self, model_path=None):
        """加载 Ultralytics SAM 3 wrapper，并应用本地 checkpoint key remap。"""
        try:
            from ultralytics import SAM

            found = self._find_sam3_checkpoint(model_path)
            if found:
                self.model = SAM(found)
                self._apply_sam3_checkpoint_remap(found)
            else:
                self.model = SAM("sam3.pt")
            if hasattr(self.model, "model") and hasattr(self.model.model, "mask_threshold"):
                self.model.model.mask_threshold = self.mask_threshold
            self.backend = "ultralytics_sam3"
            print(
                "SAM3 params: "
                f"backend=ultralytics, imgsz={self.sam_imgsz}, conf={self.sam_conf}, "
                f"mask_threshold={self.mask_threshold}, prompt_pad={self.prompt_pad}"
            )
            print(f"SAM 3 模型加载成功 (Ultralytics): {found}")
        except Exception as e:
            print(f"SAM 3 加载失败: {e}，尝试 SAM 2...")
            self._load_sam2_fallback()

    def _apply_sam3_checkpoint_remap(self, checkpoint_path):
        """Load SAM3 interactive keys that Ultralytics' stock loader misses."""
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            return
        try:
            ckpt = torch.load(checkpoint_path, map_location="cpu")
            state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            if hasattr(state, "state_dict"):
                state = state.state_dict()
            target_state = self.model.model.state_dict()
            remapped = {}
            stats = {}

            def add(src_key, dst_key, group):
                if src_key not in state or dst_key not in target_state:
                    return
                src_tensor = state[src_key]
                if tuple(src_tensor.shape) != tuple(target_state[dst_key].shape):
                    return
                remapped[dst_key] = src_tensor
                stats[group] = stats.get(group, 0) + 1

            prefix_pairs = [
                ("tracker.model.interactive_sam_prompt_encoder.", "sam_prompt_encoder.", "sam_prompt_encoder"),
                ("tracker.model.interactive_sam_mask_decoder.", "sam_mask_decoder.", "sam_mask_decoder"),
                ("tracker.model.maskmem_backbone.", "memory_encoder.", "memory_encoder"),
                ("tracker.model.transformer.encoder.", "memory_attention.", "memory_attention_direct"),
            ]
            for src_prefix, dst_prefix, group in prefix_pairs:
                for src_key in state:
                    if src_key.startswith(src_prefix):
                        add(src_key, dst_prefix + src_key[len(src_prefix) :], group)

            encoder_prefix = "tracker.model.transformer.encoder."
            attention_name_map = {
                "self_attn_q_proj.": "self_attn.q_proj.",
                "self_attn_k_proj.": "self_attn.k_proj.",
                "self_attn_v_proj.": "self_attn.v_proj.",
                "self_attn_out_proj.": "self_attn.out_proj.",
            }
            for src_key in state:
                if not src_key.startswith(encoder_prefix):
                    continue
                suffix = src_key[len(encoder_prefix) :]
                for src_part, dst_part in attention_name_map.items():
                    if src_part in suffix:
                        add(src_key, "memory_attention." + suffix.replace(src_part, dst_part), "memory_attention_attn")

            if remapped:
                self.model.model.load_state_dict(remapped, strict=False)
            print(f"SAM3 checkpoint remap loaded {len(remapped)} keys: {stats}")
        except Exception as e:
            print(f"SAM3 checkpoint remap failed: {e}")

    def _load_sam2_fallback(self):
        """备选方案：加载 SAM 2。"""
        try:
            from ultralytics import SAM

            self.model = SAM("sam2_b.pt")
            self.model_type = "sam2"
            self.backend = "ultralytics_sam2"
            print("SAM 2 模型加载成功 (Ultralytics)")
        except Exception as e:
            print(f"SAM 2 加载失败: {e}，将使用模拟模式")
            self.model = None
            self.backend = "mock"

    def _pad_bbox(self, bbox, shape_hw):
        x1, y1, x2, y2 = [float(v) for v in bbox]
        if self.prompt_pad <= 0:
            return [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]
        H, W = shape_hw
        pad_x = (x2 - x1) * self.prompt_pad
        pad_y = (y2 - y1) * self.prompt_pad
        return [
            int(round(max(0, x1 - pad_x))),
            int(round(max(0, y1 - pad_y))),
            int(round(min(W - 1, x2 + pad_x))),
            int(round(min(H - 1, y2 + pad_y))),
        ]

    def _bbox_to_normalized_cxcywh(self, bbox, shape_hw):
        H, W = shape_hw
        x1, y1, x2, y2 = [float(v) for v in bbox]
        x1, x2 = max(0.0, min(x1, W - 1.0)), max(0.0, min(x2, W - 1.0))
        y1, y2 = max(0.0, min(y1, H - 1.0)), max(0.0, min(y2, H - 1.0))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        cx = x1 + bw * 0.5
        cy = y1 + bh * 0.5
        return [cx / float(W), cy / float(H), bw / float(W), bh / float(H)]

    def _mask_tensor_to_uint8(self, mask, shape_hw):
        H, W = shape_hw
        if torch.is_tensor(mask):
            arr = mask.detach().float().cpu().numpy()
        else:
            arr = np.asarray(mask)
        arr = np.squeeze(arr)
        if arr.shape != (H, W):
            arr = cv2.resize(arr.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        return (arr > self.mask_threshold).astype(np.uint8)

    def _score_mask_against_bbox(self, mask, bbox, shape_hw, model_score=0.0):
        H, W = shape_hw
        x1, y1, x2, y2 = self._pad_bbox(bbox, (H, W))
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W - 1, x2), min(H - 1, y2)
        bbox_mask = np.zeros((H, W), dtype=np.uint8)
        if x2 >= x1 and y2 >= y1:
            bbox_mask[y1 : y2 + 1, x1 : x2 + 1] = 1
        mask_area = int(mask.sum())
        if mask_area <= 0:
            return -1e9
        inside = int((mask * bbox_mask).sum())
        outside = mask_area - inside
        bbox_area = int(bbox_mask.sum())
        inside_ratio = inside / float(max(mask_area, 1))
        coverage = inside / float(max(bbox_area, 1))
        outside_ratio = outside / float(max(mask_area, 1))
        return 2.0 * inside_ratio + coverage + 0.25 * float(model_score) - outside_ratio

    def _select_official_mask(self, masks, scores, bbox, shape_hw):
        if masks is None:
            return None
        count = int(masks.shape[0]) if hasattr(masks, "shape") and len(masks.shape) > 0 else 0
        if count == 0:
            return None
        scores_np = None
        if scores is not None:
            scores_np = scores.detach().float().cpu().numpy() if torch.is_tensor(scores) else np.asarray(scores)
            scores_np = np.squeeze(scores_np)

        best_mask = None
        best_score = -1e9
        for i in range(count):
            mask = self._mask_tensor_to_uint8(masks[i], shape_hw)
            model_score = float(scores_np[i]) if scores_np is not None and scores_np.size > i else 0.0
            score = self._score_mask_against_bbox(mask, bbox, shape_hw, model_score)
            if score > best_score:
                best_score = score
                best_mask = mask
        return best_mask

    def _prompt_for_bbox(self, bbox_data, text_prompt=None):
        if text_prompt:
            return str(text_prompt)
        for key in ("cls_name", "name", "label"):
            value = bbox_data.get(key) if isinstance(bbox_data, dict) else None
            if value:
                return str(value)
        return None

    def _official_sam3_segment(self, rgb_img, bboxes=None, text_prompt=None):
        from PIL import Image

        H, W = rgb_img.shape[:2]
        image = Image.fromarray(rgb_img.astype(np.uint8))

        if bboxes is None:
            bboxes = []

        all_masks = []
        if bboxes:
            for bbox_data in bboxes:
                bbox = bbox_data["bbox"]
                padded_bbox = self._pad_bbox(bbox, (H, W))
                state = self.processor.set_image(image)

                prompt = self._prompt_for_bbox(bbox_data, text_prompt)
                if self.use_text_prompt and prompt:
                    state = self.processor.set_text_prompt(prompt=prompt, state=state)

                if self.use_box_prompt:
                    box = self._bbox_to_normalized_cxcywh(padded_bbox, (H, W))
                    state = self.processor.add_geometric_prompt(box=box, label=True, state=state)

                mask = self._select_official_mask(
                    state.get("masks"),
                    state.get("scores"),
                    bbox,
                    (H, W),
                )
                if mask is not None:
                    all_masks.append(mask)
            return all_masks

        if not text_prompt:
            return []

        state = self.processor.set_image(image)
        state = self.processor.set_text_prompt(prompt=str(text_prompt), state=state)
        masks = state.get("masks")
        if masks is None:
            return []
        count = int(masks.shape[0]) if hasattr(masks, "shape") and len(masks.shape) > 0 else 0
        return [self._mask_tensor_to_uint8(masks[i], (H, W)) for i in range(count)]

    def segment(self, rgb_img, bboxes=None, text_prompt=None):
        """
        执行实例分割。
        Args:
            rgb_img: RGB 图像 (H, W, 3)
            bboxes: 可选，边界框列表，每个为 {'bbox': [x1,y1,x2,y2]}
            text_prompt: 可选，文本提示（SAM 3 支持）
        Returns:
            masks: list of binary masks (H, W)，每个检测物体一个掩码
        """
        if self.model is None:
            return self._mock_segment(rgb_img, bboxes)

        try:
            if self.backend == "official_sam3":
                masks = self._official_sam3_segment(rgb_img, bboxes, text_prompt)
                return masks if masks else self._mock_segment(rgb_img, bboxes)

            if text_prompt is not None and self.model_type == "sam3":
                results = self.model(rgb_img, prompts=text_prompt)
            elif bboxes is not None:
                all_masks = []
                for bbox_data in bboxes:
                    x1, y1, x2, y2 = self._pad_bbox(bbox_data["bbox"], rgb_img.shape[:2])
                    results = self.model(
                        rgb_img,
                        bboxes=[[x1, y1, x2, y2]],
                        imgsz=self.sam_imgsz,
                        conf=self.sam_conf,
                    )
                    if results and len(results) > 0 and results[0].masks is not None:
                        mask = results[0].masks.data[0].cpu().numpy()
                        all_masks.append((mask > self.mask_threshold).astype(np.uint8))
                return all_masks
            else:
                results = self.model(rgb_img)

            processed_masks = []
            if results and len(results) > 0:
                result = results[0]
                if result.masks is not None:
                    mask_data = result.masks.data.cpu().numpy()
                    for mask in mask_data:
                        processed_masks.append((mask > self.mask_threshold).astype(np.uint8))
                    return processed_masks
            return self._mock_segment(rgb_img, bboxes)

        except Exception as e:
            print(f"分割推理失败: {e}，使用模拟输出")
            return self._mock_segment(rgb_img, bboxes)

    def _mock_segment(self, rgb_img, bboxes):
        """模拟分割：为每个边界框生成圆形掩码。"""
        H, W = rgb_img.shape[:2]
        masks = []
        if bboxes is not None:
            for bbox in bboxes:
                mask = np.zeros((H, W), dtype=np.uint8)
                x1, y1, x2, y2 = bbox["bbox"]
                center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
                radius = min((x2 - x1) // 2, (y2 - y1) // 2)
                if radius > 0:
                    cv2.circle(mask, (center_x, center_y), radius, 1, -1)
                masks.append(mask)
        else:
            mask = np.zeros((H, W), dtype=np.uint8)
            cx, cy = W // 2, H // 2
            mask[cy - 50 : cy + 50, cx - 50 : cx + 50] = 1
            masks.append(mask)
        return masks

    def draw_masks(self, rgb_img, masks, alpha=0.5):
        """在图像上叠加掩码（用于可视化）。"""
        img = rgb_img.copy()
        for mask in masks:
            color = np.random.randint(0, 255, size=3)
            img[mask > 0] = img[mask > 0] * (1 - alpha) + color * alpha
        return img.astype(np.uint8)


if __name__ == "__main__":
    segmentor = Segmentor(model_type="sam3", device="cpu")
    fake_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    fake_bboxes = [{"bbox": [100, 100, 200, 200], "cls_name": "object"}]
    masks = segmentor.segment(fake_img, fake_bboxes)
    print(f"生成 {len(masks)} 个掩码")
