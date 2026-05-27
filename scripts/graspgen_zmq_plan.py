#!/usr/bin/env python3
"""Call a GraspGen ZMQ server and write grasp outputs for this project."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def add_graspgen_to_path():
    graspgen_dir = os.environ.get("GRASPGEN_DIR")
    if graspgen_dir:
        sys.path.insert(0, graspgen_dir)


def connect_client(host: str, port: int, timeout_ms: int):
    add_graspgen_to_path()
    from grasp_gen.serving.zmq_client import GraspGenClient

    return GraspGenClient(host=host, port=port, timeout_ms=timeout_ms)


def write_pose(path: Path, position, orientation, score: float):
    path.write_text(
        "position: [{}]\norientation: [{}]\nscore: {:.6f}\nsource: graspgen_zmq\n".format(
            " ".join(f"{float(x):.8g}" for x in position),
            " ".join(f"{float(x):.8g}" for x in orientation),
            score,
        ),
        encoding="utf-8",
    )


def _normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    heatmap = np.asarray(heatmap, dtype=np.float64).reshape(-1)
    finite = np.isfinite(heatmap)
    if not finite.all():
        heatmap = np.where(finite, heatmap, np.nanmin(heatmap[finite]) if finite.any() else 0.0)
    heatmap = heatmap - float(heatmap.min())
    max_value = float(heatmap.max())
    if max_value > 0:
        heatmap = heatmap / max_value
    return heatmap


def heatmap_guided_point_cloud(
    point_cloud: np.ndarray,
    heatmap: np.ndarray,
    mode: str,
    strength: float,
    gamma: float,
    top_ratio: float,
    seed: int,
    sample_num: int | None = None,
):
    """Return a point cloud whose density is biased by the affordance heatmap.

    GraspGen consumes only geometry, so this is the simplest way to let GREAT
    affect GraspGen without changing the GraspGen model: high-affordance points
    appear more often in the input cloud while some uniform mass preserves shape.
    """
    pc = np.asarray(point_cloud, dtype=np.float32)
    scores = _normalize_heatmap(heatmap)
    if len(scores) != len(pc):
        raise ValueError(f"heatmap length {len(scores)} does not match point cloud length {len(pc)}")

    mode = (mode or "none").lower()
    if mode == "none":
        return pc, np.arange(len(pc)), scores

    rng = np.random.default_rng(seed)
    sample_num = int(sample_num or len(pc))
    sample_num = max(1, sample_num)

    if mode == "topk":
        top_ratio = float(np.clip(top_ratio, 1.0 / len(pc), 1.0))
        k = max(1, int(round(len(pc) * top_ratio)))
        candidates = np.argsort(-scores)[:k]
        indices = rng.choice(candidates, size=sample_num, replace=True)
    elif mode == "weighted":
        weights = np.power(np.clip(scores, 0.0, 1.0) + 1e-6, max(float(gamma), 0.01))
        if float(weights.sum()) <= 0:
            weights = np.ones_like(weights)
        heatmap_prob = weights / float(weights.sum())
        uniform_prob = np.full(len(pc), 1.0 / len(pc), dtype=np.float64)
        strength = float(np.clip(strength, 0.0, 1.0))
        prob = (1.0 - strength) * uniform_prob + strength * heatmap_prob
        prob = prob / float(prob.sum())
        indices = rng.choice(len(pc), size=sample_num, replace=True, p=prob)
    else:
        raise ValueError(f"unknown heatmap guidance mode: {mode}")

    return pc[indices], indices.astype(np.int64), scores[indices]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run GraspGen inference through a ZMQ server.")
    parser.add_argument("--host", default=os.environ.get("GRASPGEN_SERVER_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("GRASPGEN_SERVER_PORT", "5556")))
    parser.add_argument("--timeout-ms", type=int, default=int(os.environ.get("GRASPGEN_TIMEOUT_MS", "120000")))
    parser.add_argument("--health-only", action="store_true")
    parser.add_argument("--point-cloud", default=None)
    parser.add_argument("--heatmap", default=None)
    parser.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", "output_wsl_full"))
    parser.add_argument(
        "--heatmap-mode",
        choices=["none", "weighted", "topk"],
        default=os.environ.get("GRASPGEN_HEATMAP_MODE", "none"),
        help="Use GREAT heatmap to bias the point cloud sent to GraspGen.",
    )
    parser.add_argument("--heatmap-strength", type=float, default=float(os.environ.get("GRASPGEN_HEATMAP_STRENGTH", "0.85")))
    parser.add_argument("--heatmap-gamma", type=float, default=float(os.environ.get("GRASPGEN_HEATMAP_GAMMA", "1.0")))
    parser.add_argument("--heatmap-top-ratio", type=float, default=float(os.environ.get("GRASPGEN_HEATMAP_TOP_RATIO", "0.35")))
    parser.add_argument("--heatmap-seed", type=int, default=int(os.environ.get("GRASPGEN_HEATMAP_SEED", "0")))
    parser.add_argument("--guided-sample-num", type=int, default=int(os.environ.get("GRASPGEN_GUIDED_SAMPLE_NUM", "0")))
    parser.add_argument("--num-grasps", type=int, default=int(os.environ.get("GRASPGEN_NUM_GRASPS", "200")))
    parser.add_argument("--topk", type=int, default=int(os.environ.get("GRASPGEN_TOPK", "50")))
    parser.add_argument("--min-grasps", type=int, default=int(os.environ.get("GRASPGEN_MIN_GRASPS", "10")))
    parser.add_argument("--max-tries", type=int, default=int(os.environ.get("GRASPGEN_MAX_TRIES", "6")))
    parser.add_argument(
        "--remove-outliers",
        action="store_true",
        default=os.environ.get("GRASPGEN_REMOVE_OUTLIERS", "0").lower() in {"1", "true", "yes"},
        help="Enable GraspGen point-cloud outlier removal. Disabled by default because sparse/mock RGB-D can be filtered to zero points.",
    )
    args = parser.parse_args()

    with connect_client(args.host, args.port, args.timeout_ms) as client:
        metadata = client.get_metadata()
        if args.health_only:
            print(json.dumps({"status": "ok", "metadata": metadata}, ensure_ascii=False, indent=2))
            return 0

        if not args.point_cloud:
            raise SystemExit("--point-cloud is required unless --health-only is set")
        pc = np.load(args.point_cloud).astype(np.float32)
        if pc.ndim != 2 or pc.shape[1] != 3:
            raise SystemExit(f"point cloud must be (N, 3), got {pc.shape}")
        original_pc = pc
        guidance_summary = {"mode": "none"}
        guided_indices = np.arange(len(pc), dtype=np.int64)
        guided_scores = None

        if args.heatmap_mode != "none":
            if not args.heatmap:
                raise SystemExit("--heatmap is required when --heatmap-mode is not none")
            heatmap = np.load(args.heatmap).reshape(-1)
            pc, guided_indices, guided_scores = heatmap_guided_point_cloud(
                pc,
                heatmap,
                mode=args.heatmap_mode,
                strength=args.heatmap_strength,
                gamma=args.heatmap_gamma,
                top_ratio=args.heatmap_top_ratio,
                seed=args.heatmap_seed,
                sample_num=args.guided_sample_num or len(pc),
            )
            guidance_summary = {
                "mode": args.heatmap_mode,
                "strength": float(args.heatmap_strength),
                "gamma": float(args.heatmap_gamma),
                "top_ratio": float(args.heatmap_top_ratio),
                "seed": int(args.heatmap_seed),
                "input_points": int(len(original_pc)),
                "guided_points": int(len(pc)),
                "unique_source_points": int(len(np.unique(guided_indices))),
                "source_heatmap_mean": float(np.asarray(heatmap, dtype=np.float64).mean()),
                "guided_heatmap_mean": float(np.asarray(guided_scores, dtype=np.float64).mean()),
                "guided_heatmap_max": float(np.asarray(guided_scores, dtype=np.float64).max()),
            }

        grasps, confidences = client.infer(
            pc,
            num_grasps=args.num_grasps,
            topk_num_grasps=args.topk,
            min_grasps=args.min_grasps,
            max_tries=args.max_tries,
            remove_outliers=args.remove_outliers,
        )
        grasps = np.asarray(grasps, dtype=np.float32)
        confidences = np.asarray(confidences, dtype=np.float32).reshape(-1)
        if grasps.size == 0:
            raise SystemExit("GraspGen returned no grasps")

        best_idx = int(np.argmax(confidences)) if confidences.size else 0
        best = grasps[best_idx]
        position = best[:3, 3] if best.shape == (4, 4) else best[:3]
        orientation = Rotation.from_matrix(best[:3, :3]).as_quat() if best.shape == (4, 4) else np.array([0, 0, 0, 1])
        score = float(confidences[best_idx]) if confidences.size else 1.0

        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "point_cloud_sent_to_graspgen.npy", pc)
        np.save(out / "graspgen_source_indices.npy", guided_indices)
        if guided_scores is not None:
            np.save(out / "graspgen_guided_heatmap_scores.npy", guided_scores)
        np.save(out / "graspgen_grasps.npy", grasps)
        np.save(out / "graspgen_confidences.npy", confidences)
        write_pose(out / "grasp_pose.txt", position, orientation, score)

        summary = {
            "source": "graspgen_zmq",
            "server": {"host": args.host, "port": args.port, "metadata": metadata},
            "point_cloud_shape": list(original_pc.shape),
            "graspgen_input_shape": list(pc.shape),
            "guidance": guidance_summary,
            "num_grasps": int(len(grasps)),
            "best_index": best_idx,
            "best_score": score,
            "best_position": [float(x) for x in position],
            "best_orientation_xyzw": [float(x) for x in orientation],
        }
        (out / "graspgen_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
