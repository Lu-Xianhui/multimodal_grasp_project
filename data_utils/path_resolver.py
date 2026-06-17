#!/usr/bin/env python3
"""
统一路径解析模块 (v1)
======================
消除项目中所有硬编码 /root/multimodal_grasp/ 路径。
所有模块通过此统一入口获取路径，支持环境变量覆盖。

优先级:
  1. 环境变量 (如 PROJECT_ROOT, YCB_VIDEO_DIR, INTERNVL_MODEL_DIR 等)
  2. 相对于代码仓库的路径 (基于 __file__)
  3. 当前工作目录回退

用法:
    from data_utils.path_resolver import resolve

    data_dir = resolve.data_dir("ycb_video")
    internvl_dir = resolve.model_dir("pretrained/InternVL3_5-8B")
    project_root = resolve.project_root()
"""

from __future__ import annotations

import os
from pathlib import Path


def _repo_root() -> Path:
    """返回代码仓库根目录 (rgbd_affordance_grasp_code_only)."""
    return Path(__file__).resolve().parents[2]


def _project_root() -> Path:
    """返回项目根目录 (multimodal_grasp)."""
    env_root = os.environ.get("PROJECT_ROOT", "")
    if env_root and os.path.isdir(env_root):
        return Path(env_root)
    # 从仓库根向上两级: rgbd_affordance_grasp_code_only/multimodal_grasping/data_utils
    # → multimodal_grasping → rgbd_affordance_grasp_code_only → multimodal_grasp
    return _repo_root().parent


class _PathResolver:
    """统一路径解析器 (单例模式, 通过模块级 resolve 实例访问)."""

    def __init__(self):
        self._repo = _repo_root()
        self._project = _project_root()

    def project_root(self) -> str:
        """返回项目根目录绝对路径."""
        return str(self._project)

    def repo_root(self) -> str:
        """返回代码仓库根目录绝对路径."""
        return str(self._repo)

    # ── 数据目录 ────────────────────────────────────────────

    def data_dir(self, dataset: str = "ycb_video") -> str:
        """返回数据集目录.

        支持:
          - ycb_video → $YCB_VIDEO_DIR 或 {project}/data/ycb_video
          - ycb_object_set → $YCB_OBJECT_SET_DIR 或 {project}/data/ycb_object_set
          - test_seen → $TEST_SEEN_DIR 或 {project}/test_seen
        """
        env_map = {
            "ycb_video": "YCB_VIDEO_DIR",
            "ycb_object_set": "YCB_OBJECT_SET_DIR",
            "ycb_real": "YCB_REAL_DIR",
            "test_seen": "TEST_SEEN_DIR",
        }
        env_var = env_map.get(dataset)
        if env_var:
            env_val = os.environ.get(env_var, "")
            if env_val and os.path.isdir(env_val):
                return env_val

        # 相对于项目根
        candidates = [
            self._project / "data" / dataset,
            self._project / dataset,
            self._repo / "data" / dataset,
        ]
        for c in candidates:
            if c.is_dir():
                return str(c)
        # 返回默认路径 (即使不存在, 让调用方决定如何处理)
        return str(self._project / "data" / dataset)

    # ── 模型目录 ────────────────────────────────────────────

    def model_dir(self, model: str = "pretrained/InternVL3_5-8B") -> str:
        """返回模型目录.

        支持:
          - pretrained/InternVL3_5-8B → $INTERNVL_MODEL_DIR 或 {project}/pretrained/InternVL3_5-8B
          - GraspGenModels/checkpoints → {project}/GraspGenModels/checkpoints
          - YCB_Video/models → {project}/YCB_Video/models
          - GREAT.pt → {repo}/multimodal_grasping/models/GREAT.pt
        """
        env_map = {
            "pretrained/InternVL3_5-8B": "INTERNVL_MODEL_DIR",
            "GraspGenModels/checkpoints": "GRASPGEN_MODEL_DIR",
            "YCB_Video/models": "YCB_MODELS_DIR",
        }
        env_var = env_map.get(model)
        if env_var:
            env_val = os.environ.get(env_var, "")
            if env_val and os.path.isdir(env_val):
                return env_val

        # 相对于项目根
        candidates = [
            self._project / model,
            self._repo / model,
            self._repo / "multimodal_grasping" / model,
        ]
        for c in candidates:
            if c.exists():
                return str(c)
        return str(self._project / model)

    def model_file(self, relative_path: str) -> str:
        """返回模型文件路径 (支持 models/*.pt 等).

        搜索顺序:
          1. {repo}/multimodal_grasping/{relative_path}
          2. {project}/{relative_path}
          3. 返回默认路径
        """
        candidates = [
            self._repo / "multimodal_grasping" / relative_path,
            self._repo / relative_path,
            self._project / relative_path,
        ]
        for c in candidates:
            if c.exists():
                return str(c)
        return str(self._repo / "multimodal_grasping" / relative_path)

    def internvl_model_dir(self) -> str:
        """返回 InternVL 模型目录 (常用快捷方法)."""
        env_val = os.environ.get("INTERNVL_MODEL_DIR", "")
        if env_val:
            return env_val
        return self.model_dir("pretrained/InternVL3_5-8B")

    def graspgen_checkpoints_dir(self) -> str:
        """返回 GraspGen checkpoints 目录."""
        return self.model_dir("GraspGenModels/checkpoints")

    def ycb_models_dir(self) -> str:
        """返回 YCB 3D models 目录."""
        return self.model_dir("YCB_Video/models")

    def great_model_path(self) -> str:
        """返回 GREAT.pt 模型文件路径."""
        return self.model_file("models/GREAT.pt")

    # ── 输出目录 ────────────────────────────────────────────

    def output_dir(self, subdir: str = "results") -> str:
        """返回输出目录."""
        env_val = os.environ.get("RESULTS_DIR", "")
        if env_val:
            base = Path(env_val)
        else:
            base = self._project / subdir
        return str(base)

    # ── 缓存目录 ────────────────────────────────────────────

    def cache_dir(self, cache_type: str = "internvl_hash_cache") -> str:
        """返回缓存目录."""
        env_val = os.environ.get("CACHE_DIR", "")
        if env_val:
            return str(Path(env_val) / cache_type)
        return str(self._project / "results" / "cache" / cache_type)

    # ── DINOv3 ──────────────────────────────────────────────

    def dino_repo_dir(self) -> str:
        """返回 DINOv3 torch.hub 仓库路径."""
        import torch
        hub_dir = os.path.join(torch.hub.get_dir(), "facebookresearch_dinov3_main")
        if os.path.isdir(hub_dir):
            return hub_dir
        # 回退: 用户可能手动安装到其他位置
        env_val = os.environ.get("DINOV3_REPO_DIR", "")
        if env_val:
            return env_val
        return hub_dir  # 返回默认路径, 即使可能不存在


# 模块级单例
resolve = _PathResolver()


# ── 测试 ────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"项目根:   {resolve.project_root()}")
    print(f"仓库根:   {resolve.repo_root()}")
    print(f"YCB Video: {resolve.data_dir('ycb_video')}")
    print(f"InternVL:  {resolve.internvl_model_dir()}")
    print(f"GraspGen:  {resolve.graspgen_checkpoints_dir()}")
    print(f"GREAT:     {resolve.great_model_path()}")
    print(f"DINO:      {resolve.dino_repo_dir()}")
    print(f"Output:    {resolve.output_dir()}")
    print(f"Cache:     {resolve.cache_dir()}")
