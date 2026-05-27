#!/usr/bin/env python3
"""
批量消融实验脚本 — 上服务器即跑
用法:
  python evaluate.py --device cuda --num_scenes 50 --output_dir ./eval_with_great
  python evaluate.py --device cuda --num_scenes 50 --skip_affordance --output_dir ./eval_without_great
"""

import argparse, json, os, sys, time
import cv2, numpy as np, pybullet as p, pybullet_data

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perception.segmentation import Segmentor
from perception.point_cloud import PointCloudExtractor
from affordance.affordance_predictor import create_affordance_predictor
from planning.grasp_planner import create_grasp_planner
from simulation.sim_env import SimulationEnv


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", default="data/scenes/scene_configs.json")
    p.add_argument("--instructions", default="data/scenes/instructions.json")
    p.add_argument("--output_dir", default="./eval_output")
    p.add_argument("--device", default="cuda")
    p.add_argument("--skip_affordance", action="store_true")
    p.add_argument("--great_prompt_source", default="template")
    p.add_argument("--num_scenes", type=int, default=10)
    return p.parse_args()


def render_scene(objects, w=640, h=480, fov=60, dist=0.8):
    for i in range(p.getNumBodies() - 1, -1, -1):
        if p.getBodyInfo(i)[0].decode() != "plane":
            p.removeBody(i)
    loaded = []
    for o in objects:
        u = f"ycb_objects/{o['name']}/model.urdf"
        if os.path.exists(u):
            b = p.loadURDF(u, o["position"], o.get("orientation", [0, 0, 0, 1]))
            loaded.append({"name": o["name"], "body": b, "pos": o["position"]})
    ax = np.mean([x["pos"][0] for x in loaded]) if loaded else 0.5
    ay = np.mean([x["pos"][1] for x in loaded]) if loaded else 0.0
    vm = p.computeViewMatrix([ax, ay, dist], [ax, ay, 0.1], [0, 0, 1])
    pm = p.computeProjectionMatrixFOV(fov, w / h, 0.01, 2.0)
    img = p.getCameraImage(w, h, vm, pm, renderer=p.ER_TINY_RENDERER)
    rgb = np.array(img[2]).reshape(h, w, 4)[:, :, :3].astype(np.uint8)
    dbuf = np.array(img[3]).reshape(h, w)
    depth = 2.0 * 0.01 / (2.0 - (2.0 - 0.01) * dbuf)
    return rgb, depth.astype(np.float32)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    with open(args.scenes) as f:
        scenes = json.load(f)[:args.num_scenes]
    with open(args.instructions) as f:
        instructions = json.load(f)

    print("=" * 60)
    print("Initializing...")
    segmentor = Segmentor("sam3", device=args.device)
    pc_extractor = PointCloudExtractor()
    grasp_planner = create_grasp_planner("graspgen", model_path="models/graspgen.pth", device=args.device)
    ap = None
    if not args.skip_affordance:
        ap = create_affordance_predictor("great", model_path="models/GREAT.pt",
                                          device=args.device, prompt_source=args.great_prompt_source)
        print("  GREAT: ON")
    else:
        print("  GREAT: OFF (ablation)")

    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")

    results = []
    t0 = time.time()
    for si, scene in enumerate(scenes):
        sid = scene["scene_id"]
        sdir = os.path.join(args.output_dir, f"scene_{sid:03d}")
        os.makedirs(sdir, exist_ok=True)
        onames = {o["name"] for o in scene["objects"]}
        sis = [i for i in instructions if i["target_object"] in onames] or instructions[:2]

        for ii, inst in enumerate(sis[:3]):
            tgt = inst.get("target_object", "003_cracker_box")
            print(f"\n[Scene {sid:03d}] {inst['instruction']}")
            rgb, depth = render_scene(scene["objects"])
            cv2.imwrite(f"{sdir}/rgb_{ii}.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            try:
                # SAM3 text-prompt segmentation (skip YOLO)
                oname = tgt.replace("_", " ")
                masks = segmentor.segment(rgb, text_prompt=oname)
                if not masks:
                    H, W = rgb.shape[:2]
                    masks = [np.ones((H, W), dtype=np.uint8)]

                pcs = pc_extractor.extract(rgb, depth, masks)
                if not pcs:
                    results.append({"scene": sid, "inst": ii, "success": False, "reason": "no_pc"})
                    continue
                pc = pc_extractor.downsample(pcs[0], target_num=2048)

                hm = ap.predict(rgb, pc, inst["instruction"], object_name=oname) if ap else np.ones(len(pc)) / len(pc)
                gp = grasp_planner.plan(pc, hm)

                sim = SimulationEnv(gui=False)
                try:
                    sim.load_ycb_object(tgt, position=gp["position"])
                except Exception:
                    c = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.04, 0.04, 0.04])
                    p.createMultiBody(baseMass=0.1, baseCollisionShapeIndex=c, basePosition=gp["position"])
                ok = sim.execute_grasp(gp)
                sim.disconnect()

                r = {"scene": sid, "inst": ii, "instruction": inst["instruction"],
                     "target": tgt, "success": ok,
                     "position": gp["position"].tolist(), "score": float(gp["score"]),
                     "affordance": not args.skip_affordance}
                results.append(r)
                print(f"  {'OK' if ok else 'FAIL'}")
                if ok:
                    np.save(f"{sdir}/heatmap_{ii}.npy", hm)
                    np.save(f"{sdir}/pc_{ii}.npy", pc)
            except Exception as e:
                print(f"  [ERR] {e}")
                results.append({"scene": sid, "inst": ii, "success": False, "reason": str(e)[:120]})

    p.disconnect()
    elapsed = time.time() - t0
    with open(f"{args.output_dir}/results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    n = sum(1 for r in results if r.get("success"))
    tag = "w/ GREAT" if not args.skip_affordance else "w/o GREAT"
    print(f"\n{'=' * 60}\n{tag}: {n}/{len(results)} ({n/len(results)*100:.1f}%)\n{elapsed:.0f}s\n{'=' * 60}")


if __name__ == "__main__":
    main()
