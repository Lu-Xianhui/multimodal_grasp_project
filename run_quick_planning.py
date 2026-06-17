#!/usr/bin/env python3
"""极简规划评估 — 跳过 InternVL/GREAT 加载, 直接用几何启发式热力图 + plan_quality."""
import json, os, sys, time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from data_utils.heuristic_heatmap import compute_heuristic_heatmap
from data_utils.plan_quality import assess_plan
from data_utils.path_resolver import resolve

# ── YCB 21 物体 ──
YCBV_21 = [
    "002_master_chef_can", "003_cracker_box", "004_sugar_box",
    "005_tomato_soup_can", "006_mustard_bottle", "007_tuna_fish_can",
    "008_pudding_box", "009_gelatin_box", "010_potted_meat_can",
    "011_banana", "019_pitcher_base", "021_bleach_cleanser",
    "024_bowl", "025_mug", "035_power_drill",
    "036_wood_block", "037_scissors", "040_large_marker",
    "051_large_clamp", "052_extra_large_clamp", "061_foam_brick",
]

def main():
    attempts = 3
    output_dir = resolve.output_dir("results/eval_full")
    os.makedirs(output_dir, exist_ok=True)

    # ── 加载 GraspGen ──
    print("加载 GraspGen...")
    from planning.grasp_planner import create_grasp_planner
    model_dir = os.path.normpath(os.path.join(_HERE, '..', '..', 'GraspGenModels', 'checkpoints'))
    gen_model = os.path.join(model_dir, 'graspgen_robotiq_2f_140_gen.pth')
    planner = create_grasp_planner('graspgen', model_path=gen_model, device='cuda')
    print(f"  GraspGen 真实推理: {'✅' if planner.model_available else '❌ MOCK'}")

    # ── 加载点云 ──
    from perception.point_cloud import PointCloudExtractor
    pc_ext = PointCloudExtractor()

    per_object = {}
    total_success = 0
    total_attempts = 0
    t_start = time.time()

    for obj_name in YCBV_21:
        obj_success = 0
        obj_results = []

        try:
            pc = pc_ext.load_object_set_cloud(obj_name, num_points=2048)
            if pc is None:
                per_object[obj_name] = {"success": 0, "attempts": 0, "error": "no_point_cloud"}
                continue
        except Exception as e:
            per_object[obj_name] = {"success": 0, "attempts": 0, "error": str(e)[:100]}
            continue

        for attempt in range(attempts):
            try:
                pc_centered = pc - pc.mean(axis=0)
                # 几何启发式热力图 (无需 GREAT/InternVL)
                hm = compute_heuristic_heatmap(pc_centered, method="default")
                # GraspGen 规划
                gp = planner.plan(pc_centered, hm)
                # 规划质量评估
                quality = assess_plan(gp, pc_centered, hm)  # v2: 使用宽松默认值 (适配夹爪位姿)
                success = quality["success"]

                obj_results.append({
                    "attempt": attempt + 1,
                    "score": round(float(gp.get("score", 0)), 4),
                    "position": [round(float(v), 4) for v in gp.get("position", [0, 0, 0])],
                    "plan_success": bool(success),
                    "plan_quality": quality,
                    "is_mock": bool(gp.get("is_mock", False)),
                })
                if success:
                    obj_success += 1
                    total_success += 1
                total_attempts += 1
            except Exception as e:
                obj_results.append({"attempt": attempt + 1, "error": str(e)[:100]})
                total_attempts += 1

        per_object[obj_name] = {
            "success": obj_success,
            "attempts": attempts,
            "success_rate": round(obj_success / max(attempts, 1), 3),
            "results": obj_results,
        }
        print(f"  {obj_name}: {obj_success}/{attempts}")

    # ── 汇总 ──
    summary = {
        "mode": "planning_quick_baseline",
        "eval_method": "no_simulation",
        "heatmap_source": "geometric_heuristic",
        "graspgen_model_available": planner.model_available,
        "n_objects": len(YCBV_21),
        "attempts_per_object": attempts,
        "total_attempts": total_attempts,
        "total_success": total_success,
        "success_rate": round(total_success / max(total_attempts, 1), 4),
        "per_object": per_object,
        "elapsed_s": round(time.time() - t_start, 1),
    }

    out_path = os.path.join(output_dir, "planning_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"📊 规划评估结果 (无仿真, 几何启发式热力图):")
    print(f"  总尝试: {total_attempts} | 成功: {total_success} | 成功率: {summary['success_rate']:.1%}")
    print(f"  GraspGen: {'✅ 真实推理' if planner.model_available else '❌ MOCK'}")
    print(f"  耗时: {summary['elapsed_s']:.0f}s")
    print(f"  报告: {out_path}")

    # 按物体列出
    for obj_name, obj_data in sorted(per_object.items()):
        sr = obj_data.get("success_rate", 0)
        icon = "✅" if sr > 0.5 else ("🟡" if sr > 0 else "❌")
        print(f"  {icon} {obj_name}: {obj_data['success']}/{obj_data['attempts']} ({sr:.0%})")

if __name__ == "__main__":
    main()
