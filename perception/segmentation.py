import os, sys
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image

class Segmentor:
    def __init__(self, model_type="sam3", device="cuda", model_path=None):
        self.device = device
        self.model = None; self.processor = None
        self.model_type = model_type; self.backend = None
        self.sam_backend = os.environ.get("SAM3_BACKEND", "official").strip().lower()
        self.sam_conf = float(os.environ.get("SAM3_CONF", "0.10"))
        self.mask_threshold = float(os.environ.get("SAM3_MASK_THRESHOLD", "0.0"))
        self.prompt_pad = float(os.environ.get("SAM3_PROMPT_PAD", "0.05"))
        self.use_text_prompt = os.environ.get("SAM3_USE_TEXT_PROMPT", "1").strip().lower() not in {"0","false","no"}
        self.use_box_prompt = os.environ.get("SAM3_USE_BOX_PROMPT", "1").strip().lower() not in {"0","false","no"}
        self._load_model(model_path)
    def _repo_root(self): return Path(__file__).resolve().parents[2]
    def _find_sam3_checkpoint(self, model_path=None):
        repo_root = self._repo_root()
        candidates = []
        for v in [model_path, os.environ.get("SAM3_CHECKPOINT")]:
            if v: candidates.append(Path(v))
        for base in [repo_root, Path.cwd()]:
            candidates.extend([base/"models"/"sam3.pt", base/"multimodal_grasping"/"models"/"sam3.pt"])
        for c in candidates:
            c = c.expanduser()
            if c.exists(): return str(c.resolve())
        return None
    def _find_official_sam3_root(self):
        repo_root = self._repo_root()
        for cand in [os.environ.get("SAM3_OFFICIAL_ROOT"), repo_root/"pretrained"/"sam3-main", 
                     repo_root.parent/"pretrained"/"sam3-main", Path.cwd()/"pretrained"/"sam3-main"]:
            if cand and (Path(cand)/"sam3"/"model_builder.py").exists():
                return str(Path(cand).resolve())
        return None
    def _load_model(self, model_path=None):
        # v7: 从源头隔离 dtype — 在加载 SAM3 前显式设置默认 dtype 为 fp32
        # 这防止 InternVL 的 bf16 autocast 污染 SAM3 的模型构建
        import torch
        _prev_default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            if self.model_type == "sam3" and self.sam_backend in {"official","sam3"}:
                try:
                    self._load_official_sam3(model_path)
                    torch.set_default_dtype(_prev_default_dtype)
                    return
                except Exception as e:
                    print(f"Official SAM3 failed: {e}")
            try:
                from ultralytics import SAM
                found = self._find_sam3_checkpoint(model_path)
                self.model = SAM(found) if found else SAM("sam3.pt")
                self.backend = "ultralytics_sam3"
                print(f"SAM3 (Ultralytics) loaded: {found}")
            except:
                self.model = None
                self.backend = "mock"
        finally:
            torch.set_default_dtype(_prev_default_dtype)
    def _load_official_sam3(self, model_path=None):
        root = self._find_official_sam3_root()
        if not root: raise FileNotFoundError("SAM3 official root not found")
        ckpt = self._find_sam3_checkpoint(model_path)
        if not ckpt: raise FileNotFoundError("SAM3 checkpoint not found")
        if root not in sys.path: sys.path.insert(0, root)
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
        _sam_dev = self.device
        self.model = build_sam3_image_model(checkpoint_path=ckpt, load_from_HF=False,
            enable_inst_interactivity=True, device=_sam_dev, eval_mode=True)
        # 确保模型在正确设备上
        if hasattr(self.model, 'to') and _sam_dev != 'cpu':
            self.model = self.model.to(_sam_dev)
        self.processor = Sam3Processor(self.model, confidence_threshold=self.sam_conf, device=_sam_dev)
        self.backend = "official_sam3"
        print(f"SAM3 (official) loaded: {ckpt}")
    def _pad_bbox(self, bbox, shape_hw):
        x1,y1,x2,y2 = [float(v) for v in bbox]
        if self.prompt_pad <= 0: return [int(round(v)) for v in [x1,y1,x2,y2]]
        H,W = shape_hw
        px = (x2-x1)*self.prompt_pad; py = (y2-y1)*self.prompt_pad
        return [int(round(max(0,x1-px))), int(round(max(0,y1-py))),
                int(round(min(W-1,x2+px))), int(round(min(H-1,y2+py)))]
    def _verify_mask_quality(self, mask, bbox, shape_hw):
        """验证mask与prompt bbox的一致性, 返回 (iou, area_ratio, is_ok, reason)."""
        H, W = shape_hw
        x1, y1, x2, y2 = [int(v) for v in bbox]
        bm = np.zeros((H, W), dtype=np.uint8)
        if x2 > x1 and y2 > y1:
            bm[y1:y2+1, x1:x2+1] = 1
        
        inter = int((mask & bm).sum())
        union = int((mask | bm).sum())
        iou = inter / max(union, 1)
        
        bbox_area = max(int(bm.sum()), 1)
        mask_area = max(int(mask.sum()), 1)
        area_ratio = mask_area / bbox_area
        
        reasons = []
        if iou < 0.25:
            reasons.append(f"Low IoU ({iou:.3f})")
        if area_ratio < 0.15:
            reasons.append(f"Mask too small vs bbox (ratio={area_ratio:.3f})")
        elif area_ratio > 3.0:
            reasons.append(f"Mask too large vs bbox (ratio={area_ratio:.3f})")
        
        is_ok = len(reasons) == 0
        return iou, area_ratio, is_ok, "; ".join(reasons) if reasons else "ok"
    
    def _bbox_to_normalized_cxcywh(self, bbox, shape_hw):
        H,W = shape_hw; x1,y1,x2,y2 = [float(v) for v in bbox]
        bw,bh = max(1.0,x2-x1), max(1.0,y2-y1)
        return [(x1+bw*0.5)/W, (y1+bh*0.5)/H, bw/W, bh/H]
    def _mask_tensor_to_uint8(self, mask, shape_hw):
        H,W = shape_hw
        arr = mask.detach().float().cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask)
        arr = np.squeeze(arr)
        if arr.shape != (H,W): arr = cv2.resize(arr.astype(np.float32), (W,H), interpolation=cv2.INTER_LINEAR)
        return (arr > self.mask_threshold).astype(np.uint8)
    def _score_mask_against_bbox(self, mask, bbox, shape_hw, model_score=0.0):
        H,W = shape_hw; x1,y1,x2,y2 = self._pad_bbox(bbox,(H,W))
        bm = np.zeros((H,W),dtype=np.uint8)
        if x2>x1 and y2>y1: bm[y1:y2+1,x1:x2+1]=1
        ma = int(mask.sum())
        if ma<=0: return -1e9
        inside = int((mask*bm).sum()); outside = ma-inside
        ba = int(bm.sum())
        return 2.0*inside/max(ma,1) + inside/max(ba,1) + 0.25*float(model_score) - outside/max(ma,1)
    def _select_official_mask(self, masks, scores, bbox, shape_hw):
        if masks is None: return None
        if hasattr(masks,"shape"):
            nd = len(masks.shape)
            if nd==0: return None
            if nd==2: masks = masks.unsqueeze(0)
            count = int(masks.shape[0])
        else: count = 0
        if count==0: return None
        best_mask, best_score = None, -1e9
        for i in range(count):
            m = self._mask_tensor_to_uint8(masks[i], shape_hw)
            ms = 0.0
            if scores is not None:
                sd = scores.detach().float().cpu().numpy() if torch.is_tensor(scores) else np.asarray(scores)
                sd = np.atleast_1d(np.squeeze(sd))
                ms = float(sd[i]) if len(sd)>i else 0.0
            sc = self._score_mask_against_bbox(m, bbox, shape_hw, ms)
            if sc > best_score: best_score = sc; best_mask = m
        return best_mask
    def _prompt_for_bbox(self, bbox_data, text_prompt=None):
        if text_prompt: return str(text_prompt)
        for k in ("cls_name","name","label"):
            if isinstance(bbox_data,dict) and bbox_data.get(k): return str(bbox_data[k])
        return None
    def _official_sam3_segment(self, rgb_img, bboxes=None, text_prompt=None):
        H,W = rgb_img.shape[:2]
        image = Image.fromarray(rgb_img.astype(np.uint8))
        if bboxes is None: bboxes = []
        all_masks = []
        if bboxes:
            for bbox_data in bboxes:
                try:
                    bbox = bbox_data["bbox"]
                    pb = self._pad_bbox(bbox,(H,W))
                    if pb[2]<=pb[0] or pb[3]<=pb[1]: continue
                    # v7: 显式 CUDA 设备上下文 — 防止 SAM3 内部在错误 GPU 上创建 tensor
                    # 使用整数设备索引 (如 1) 而非 torch.device 对象
                    import torch as _torch
                    if _torch.cuda.is_available() and 'cuda' in str(self.device):
                        _dev_idx = int(str(self.device).split(':')[-1]) if ':' in str(self.device) else 0
                    else:
                        _dev_idx = None
                    _ctx = _torch.cuda.device(_dev_idx) if _dev_idx is not None else contextlib.nullcontext()
                    import contextlib
                    with _ctx:
                        state = self.processor.set_image(image)
                        prompt = self._prompt_for_bbox(bbox_data, text_prompt)
                        if self.use_text_prompt and prompt:
                            state = self.processor.set_text_prompt(prompt=prompt, state=state)
                        if self.use_box_prompt:
                            box = self._bbox_to_normalized_cxcywh(pb,(H,W))
                            state = self.processor.add_geometric_prompt(box=box, label=True, state=state)
                    mask = self._select_official_mask(state.get("masks"), state.get("scores"), bbox, (H,W))
                    if mask is not None: all_masks.append(mask)
                except Exception as e:
                    print(f"  SAM bbox {bbox_data.get('cls_name','?')} 推理失败: {e}")
                    continue
            return all_masks
        if not text_prompt: return []
        state = self.processor.set_image(image)
        state = self.processor.set_text_prompt(prompt=str(text_prompt), state=state)
        masks = state.get("masks")
        if masks is None: return []
        count = int(masks.shape[0]) if hasattr(masks,"shape") and len(masks.shape)>0 else 0
        return [self._mask_tensor_to_uint8(masks[i],(H,W)) for i in range(count)]
    def segment(self, rgb_img, bboxes=None, text_prompt=None):
        if self.model is None: return self._mock_segment(rgb_img, bboxes)
        self._last_mask_qualities = []  # 存储每个mask的质量信息
        try:
            if self.backend == "official_sam3":
                masks = self._official_sam3_segment(rgb_img, bboxes, text_prompt)
                result = masks if masks else self._mock_segment(rgb_img, bboxes)
                # 官方后端已有_select_official_mask做选择, 这里只记录质量
                if bboxes and result:
                    for i, (m, bd) in enumerate(zip(result, bboxes)):
                        if i < len(bboxes):
                            iou, ar, ok, reason = self._verify_mask_quality(m, bd["bbox"], rgb_img.shape[:2])
                            self._last_mask_qualities.append({"iou": iou, "area_ratio": ar, "ok": ok, "reason": reason})
                return result
            if bboxes:
                all_masks = []
                for bd in bboxes:
                    x1,y1,x2,y2 = self._pad_bbox(bd["bbox"], rgb_img.shape[:2])
                    results = self.model(rgb_img, bboxes=[[x1,y1,x2,y2]],
                                         imgsz=int(os.environ.get("SAM3_IMGSZ","1008")),
                                         conf=self.sam_conf)
                    if results and len(results)>0 and results[0].masks is not None:
                        masks_data = results[0].masks.data  # (N, H, W)
                        n_candidates = masks_data.shape[0] if hasattr(masks_data, 'shape') else 0
                        if n_candidates > 1:
                            # 从多个候选mask中选择与bbox最匹配的
                            best_mask = None; best_score = -1e9
                            for mi in range(n_candidates):
                                m_cand = (masks_data[mi].cpu().numpy() > self.mask_threshold).astype(np.uint8)
                                sc = self._score_mask_against_bbox(m_cand, bd["bbox"], rgb_img.shape[:2])
                                if sc > best_score:
                                    best_score = sc; best_mask = m_cand
                            if best_mask is not None:
                                all_masks.append(best_mask)
                        elif n_candidates == 1:
                            all_masks.append((masks_data[0].cpu().numpy() > self.mask_threshold).astype(np.uint8))
                        else:
                            all_masks.append(np.zeros(rgb_img.shape[:2], dtype=np.uint8))
                
                # 验证每个mask的质量
                for i, (m, bd) in enumerate(zip(all_masks, bboxes)):
                    if i < len(bboxes) and m is not None:
                        iou, ar, ok, reason = self._verify_mask_quality(m, bd["bbox"], rgb_img.shape[:2])
                        self._last_mask_qualities.append({"iou": iou, "area_ratio": ar, "ok": ok, "reason": reason})
                        if not ok:
                            print(f"  ⚠️ SAM mask[{i}] quality: {reason} (IoU={iou:.3f}, area_ratio={ar:.3f})")
                return all_masks
            results = self.model(rgb_img)
            if results and len(results)>0 and results[0].masks is not None:
                return [(m>self.mask_threshold).astype(np.uint8) for m in results[0].masks.data.cpu().numpy()]
            return self._mock_segment(rgb_img, bboxes)
        except Exception as e:
            print(f"分割推理失败: {e}")
            return self._mock_segment(rgb_img, bboxes)
    
    def get_last_mask_qualities(self):
        """返回最近一次segment()调用中每个mask的质量诊断信息."""
        return getattr(self, '_last_mask_qualities', [])
    def _mock_segment(self, rgb_img, bboxes):
        H,W = rgb_img.shape[:2]; masks = []
        if bboxes:
            for bd in bboxes:
                m = np.zeros((H,W),dtype=np.uint8)
                x1,y1,x2,y2 = [int(v) for v in bd["bbox"]]
                if x2>x1 and y2>y1: m[max(0,y1):min(H-1,y2),max(0,x1):min(W-1,x2)] = 1
                masks.append(m)
        else:
            m = np.zeros((H,W),dtype=np.uint8)
            m[H//2-50:H//2+50,W//2-50:W//2+50] = 1; masks.append(m)
        return masks
    def draw_masks(self, rgb_img, masks, alpha=0.5):
        img = rgb_img.copy()
        for mask in masks:
            color = np.random.randint(0,255,size=3)
            img[mask>0] = img[mask>0]*(1-alpha)+color*alpha
        return img.astype(np.uint8)
