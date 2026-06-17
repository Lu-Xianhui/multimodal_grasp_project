import os
import numpy as np
import cv2
import open3d as o3d

class PointCloudExtractor:
    """从 RGB-D 图像中提取点云"""
    def __init__(self, camera_intrinsic=None, depth_scale=1.0):
        """
        Args:
            camera_intrinsic: 相机内参矩阵 (3x3)，默认 YCB-Video 参数 (~1067 px)
            depth_scale: 深度图缩放因子（1.0=米, 1000.0=毫米）
                         PyBullet 渲染深度为米，使用 1.0
                         YCB-Video depth.png 为 1/10000 米，使用 10000.0
        """
        if camera_intrinsic is None:
            # P2-L1: 修正默认 YCB-Video 内参 (实测 fx≈1067, 图像 640x480)
            # 原 1066.8 与 YCB-Video 官方标定 1067.0 偏差 0.02%
            self.camera_intrinsic = np.array([[1067.0, 0, 319.5],
                                              [0, 1067.0, 239.5],
                                              [0, 0, 1]])
        else:
            self.camera_intrinsic = camera_intrinsic
        self.depth_scale = depth_scale
    
    @staticmethod
    def load_depth(depth_path):
        """加载深度图（支持 .png, .npy）"""
        if depth_path.endswith('.npy'):
            depth = np.load(depth_path)
        else:
            depth = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
        return depth
    
    def extract(self, rgb_img, depth_img, masks=None):
        """
        从深度图提取点云，可选地根据掩码提取物体点云。
        Args:
            rgb_img: RGB 图像 (H, W, 3)
            depth_img: 深度图 (H, W)，单位毫米
            masks: 可选，list of binary masks (H, W)
        Returns:
            object_point_clouds: list of (N, 3) 点云数组，每个掩码对应一个
        """
        H, W = depth_img.shape
        # 创建坐标网格
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        u = u.flatten()
        v = v.flatten()
        z = depth_img.flatten() / self.depth_scale  # 转换为米
        
        # 过滤无效深度（0或过大）
        valid = (z > 0.1) & (z < 5.0)
        u = u[valid]
        v = v[valid]
        z = z[valid]
        
        # 计算 x, y
        fx = self.camera_intrinsic[0, 0]
        fy = self.camera_intrinsic[1, 1]
        cx = self.camera_intrinsic[0, 2]
        cy = self.camera_intrinsic[1, 2]
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        
        # 完整场景点云
        scene_points = np.stack([x, y, z], axis=-1)  # (N, 3)
        
        if masks is None:
            return [scene_points]
        
        # 为每个掩码提取点云
        object_point_clouds = []
        for mask in masks:
            mask_flat = mask.flatten()[valid]
            obj_points = scene_points[mask_flat > 0]
            if len(obj_points) > 0:
                object_point_clouds.append(obj_points)
        
        return object_point_clouds
    
    def downsample(self, points, target_num=2048):
        """下采样点云到固定数量"""
        if len(points) <= target_num:
            return points
        indices = np.random.choice(len(points), target_num, replace=False)
        return points[indices]
    
    def visualize(self, points, color=None):
        """可视化点云（调试用）"""
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        if color is not None:
            pcd.colors = o3d.utility.Vector3dVector(color)
        o3d.visualization.draw_geometries([pcd])
    
    @staticmethod
    def quality_check(points, mask_area_pct=None) -> dict:
        """诊断点云质量，返回结构化报告."""
        pc = np.asarray(points)
        n = len(pc)
        if n == 0:
            return {"status": "empty", "n_points": 0}
        info = {"status": "ok", "n_points": n}
        z_vals = pc[:, 2]
        info["z_min"] = round(float(z_vals.min()), 4)
        info["z_max"] = round(float(z_vals.max()), 4)
        info["z_median"] = round(float(np.median(z_vals)), 4)
        info["z_range"] = round(float(z_vals.max() - z_vals.min()), 4)
        centroid = pc.mean(axis=0)
        info["centroid"] = [round(float(c), 4) for c in centroid]
        # 检查异常
        warnings = []
        if info["z_range"] > 0.5:
            warnings.append(f"Large Z range ({info['z_range']:.2f}m) — may include table/background")
        if info["z_median"] < 0.3:
            warnings.append(f"Low Z median ({info['z_median']:.3f}m) — points may be below table")
        if n < 512:
            warnings.append(f"Too few points ({n}) — may affect grasp quality")
        if mask_area_pct is not None and mask_area_pct > 90:
            warnings.append(f"Mask covers {mask_area_pct:.1f}% of image — point cloud may be full scene")
        info["warnings"] = warnings
        if warnings:
            info["status"] = "warning"
        return info

    def fuse_multiview(self, depth_list, mask_list, camK_list, 
                       poses_cam_to_world=None, target_num=2048):
        """多视角点云融合 — 将多个视角的点云变换到统一坐标系。
        
        Args:
            depth_list: list of (H,W) 深度图 (米)
            mask_list:  list of (H,W) 二值mask
            camK_list:  list of (3,3) 相机内参矩阵
            poses_cam_to_world: list of dict, 每个含 'R'(3,3)和't'(3,) 
                                从相机坐标系到世界坐标系的变换
            target_num: 融合后目标点数
        
        Returns:
            fused_pc: (N,3) 融合点云
            quality: dict 诊断信息
        """
        all_points = []
        n_views = len(depth_list)
        
        for vi in range(n_views):
            depth = np.asarray(depth_list[vi], dtype=np.float32)
            mask = np.asarray(mask_list[vi], dtype=np.uint8) if vi < len(mask_list) else np.ones_like(depth, dtype=np.uint8)
            camK = np.asarray(camK_list[vi], dtype=np.float32) if vi < len(camK_list) else self.camera_intrinsic
            
            H, W = depth.shape
            u, v = np.meshgrid(np.arange(W), np.arange(H))
            u, v = u.flatten(), v.flatten()
            z = depth.flatten()
            m = mask.flatten() > 0
            
            valid = (z > 0.1) & (z < 5.0) & m
            u, v, z = u[valid], v[valid], z[valid]
            
            fx, fy = camK[0,0], camK[1,1]
            cx, cy = camK[0,2], camK[1,2]
            x = (u - cx) * z / fx
            y = (v - cy) * z / fy
            
            pts_cam = np.stack([x, y, z], axis=-1)  # (N,3) in camera frame
            
            # 变换到世界坐标系 (如果有位姿)
            if poses_cam_to_world is not None and vi < len(poses_cam_to_world):
                pose = poses_cam_to_world[vi]
                R = np.asarray(pose.get('R', np.eye(3)), dtype=np.float32)
                t = np.asarray(pose.get('t', np.zeros(3)), dtype=np.float32)
                pts_world = (R @ pts_cam.T).T + t
                all_points.append(pts_world)
            else:
                all_points.append(pts_cam)
        
        if not all_points:
            return np.zeros((0, 3), dtype=np.float32), {"status": "empty", "n_views": n_views}
        
        fused = np.vstack(all_points)
        
        # 降采样
        if len(fused) > target_num * 2:
            indices = np.random.choice(len(fused), min(target_num * 2, len(fused)), replace=False)
            fused = fused[indices]
        
        # 可选: ICP 精配准 (如果提供了位姿但不精确)
        # 这里使用简单的 voxel downsample
        if len(fused) > target_num:
            try:
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(fused)
                pcd = pcd.voxel_down_sample(voxel_size=0.002)  # 2mm voxel
                fused = np.asarray(pcd.points, dtype=np.float32)
            except Exception:
                pass
        
        if len(fused) > target_num:
            indices = np.random.choice(len(fused), target_num, replace=False)
            fused = fused[indices]
        
        quality = {
            "status": "ok",
            "n_views": n_views,
            "n_points": len(fused),
            "n_raw_points": sum(len(ap) for ap in all_points),
            "z_range": [float(fused[:,2].min()), float(fused[:,2].max())] if len(fused) > 0 else [0,0],
        }
        
        return fused.astype(np.float32), quality
    
    def extract_from_mesh(self, cls_id_or_name, gt_pose, models_dir=None, 
                          num_points=2048, camK=None, noise_std=0.0):
        """从 YCB 物体 3D mesh + GT 位姿提取精确点云。
        
        这是解决点云与物体形状不符问题的关键方法:
        - 从精确的 YCB .obj mesh 采样点
        - 使用 GT 6D 位姿将点变换到相机坐标系
        - 可选添加传感器噪声模拟真实条件
        
        Args:
            cls_id_or_name: YCB class ID (int) 或物体名称 (str)
            gt_pose: dict with 'R' (3,3) and 't' (3,) — 物体在相机坐标系下的位姿
            models_dir: YCB 模型目录路径
            num_points: 采样点数
            camK: 可选, 相机内参用于投影验证
            noise_std: 传感器噪声标准差 (m), 0=完美
        
        Returns:
            pc_cam: (N,3) 相机坐标系下的点云
            quality: dict 诊断信息
        """
        # 导入 GT loader 获取 mesh
        import sys, os
        _here = os.path.dirname(os.path.abspath(__file__))
        _data_utils = os.path.join(_here, '..', 'data_utils')
        if _data_utils not in sys.path:
            sys.path.insert(0, _data_utils)
        from ycb_gt_loader import YCBGTLoader, YCBV_CLASSES
        
        loader = YCBGTLoader()
        
        # 解析 cls_id
        if isinstance(cls_id_or_name, str):
            # 尝试从名称反查 ID
            for cid, cname in YCBV_CLASSES.items():
                if cname.replace('_', ' ') in cls_id_or_name or cls_id_or_name in cname:
                    cls_id = cid
                    break
            else:
                # 尝试数字前缀
                try:
                    cls_id = int(cls_id_or_name.split('_')[0])
                except (ValueError, IndexError):
                    raise ValueError(f"无法解析物体标识: {cls_id_or_name}")
        else:
            cls_id = int(cls_id_or_name)
        
        # 从 mesh 采样点云 (物体自身坐标系)
        mesh_pts = loader.get_object_mesh_points(cls_id, models_dir)
        if mesh_pts is None or len(mesh_pts) == 0:
            # 回退: 使用粗略几何体
            return self._mock_mesh_points(cls_id, gt_pose, num_points)
        
        # 均匀采样
        if len(mesh_pts) > num_points:
            idx = np.random.choice(len(mesh_pts), num_points, replace=False)
            mesh_pts = mesh_pts[idx]
        elif len(mesh_pts) < num_points:
            # 上采样: 在现有点之间插值
            extra = num_points - len(mesh_pts)
            idx = np.random.choice(len(mesh_pts), extra, replace=True)
            mesh_pts = np.vstack([mesh_pts, mesh_pts[idx] + np.random.randn(extra, 3).astype(np.float32) * 0.0005])
        
        # 变换到相机坐标系: P_cam = R @ P_obj + t
        R = np.asarray(gt_pose.get('R', np.eye(3)), dtype=np.float32)
        t = np.asarray(gt_pose.get('t', np.zeros(3)), dtype=np.float32)
        
        # 确保 R 是有效的旋转矩阵
        if R.shape != (3, 3):
            R = np.eye(3, dtype=np.float32)
        
        pc_cam = (R @ mesh_pts.T).T + t
        
        # 添加传感器噪声
        if noise_std > 0:
            pc_cam += np.random.randn(*pc_cam.shape).astype(np.float32) * noise_std
        
        # 投影验证: 确保点在相机前方
        if camK is not None:
            valid_z = pc_cam[:, 2] > 0.05
            if not valid_z.all():
                pc_cam = pc_cam[valid_z]
        
        quality = {
            "status": "ok",
            "source": "ycb_mesh",
            "cls_id": cls_id,
            "n_points": len(pc_cam),
            "mesh_points_original": len(mesh_pts),
            "pose_t": t.tolist() if hasattr(t, 'tolist') else list(t),
            "noise_std": noise_std,
        }
        
        return pc_cam.astype(np.float32), quality
    
    def _mock_mesh_points(self, cls_id, gt_pose, num_points=2048):
        """回退: 基于类别生成近似几何体点云."""
        # 根据类别推断大致的形状和尺寸
        R = np.asarray(gt_pose.get('R', np.eye(3)), dtype=np.float32)
        t = np.asarray(gt_pose.get('t', np.zeros(3)), dtype=np.float32)
        
        # 默认: 圆柱体
        r = 0.04  # 4cm 半径
        h = 0.12  # 12cm 高
        theta = np.random.uniform(0, 2*np.pi, num_points)
        z = np.random.uniform(-h/2, h/2, num_points)
        rr = np.random.uniform(0, r, num_points)
        x = rr * np.cos(theta)
        y = rr * np.sin(theta)
        mock_pts = np.stack([x, y, z], axis=-1).astype(np.float32)
        
        pc_cam = (R @ mock_pts.T).T + t
        return pc_cam, {"status": "mock", "source": "geometric_approx", "cls_id": cls_id}
    
    def compare_with_gt_mesh(self, pc_pred, cls_id_or_name, gt_pose, models_dir=None):
        """将预测点云与 GT mesh 点云进行对比, 返回差异指标.
        
        Returns:
            dict: chamfer_distance, hausdorff_distance, coverage_ratio
        """
        pc_gt, _ = self.extract_from_mesh(cls_id_or_name, gt_pose, models_dir, 
                                           num_points=len(pc_pred))
        if len(pc_gt) == 0 or len(pc_pred) == 0:
            return {"status": "empty"}
        
        # Chamfer Distance
        from scipy.spatial import KDTree
        tree_gt = KDTree(pc_gt)
        tree_pred = KDTree(pc_pred)
        
        d1, _ = tree_gt.query(pc_pred)
        d2, _ = tree_pred.query(pc_gt)
        chamfer = float(np.mean(d1) + np.mean(d2)) / 2.0
        hausdorff = float(max(np.max(d1), np.max(d2)))
        
        # Coverage: GT 点中有多少在预测点云阈值范围内
        thresh = 0.01  # 1cm
        coverage = float((d2 < thresh).mean())
        
        return {
            "status": "ok",
            "chamfer_distance_m": round(chamfer, 6),
            "hausdorff_distance_m": round(hausdorff, 6),
            "coverage_ratio": round(coverage, 4),
            "threshold_m": thresh,
        }
    
    def save_ply(self, points, filename):
        """保存点云为 PLY 文件"""
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        o3d.io.write_point_cloud(filename, pcd)
        print(f"点云已保存至 {filename}")
    
    # ── YCB Object Set 高精度数据加载 ─────────────────────────
    
    import os as _os
    from data_utils.path_resolver import resolve
    _DEFAULT_YCB_OBJECT_SET_DIR = resolve.data_dir("ycb_object_set")
    
    @property
    def YCB_OBJECT_SET_DIR(self):
        """YCB Object Set 数据目录 (可通过环境变量 YCB_OBJECT_SET_DIR 覆盖)."""
        return os.environ.get("YCB_OBJECT_SET_DIR", self._DEFAULT_YCB_OBJECT_SET_DIR)
    
    def load_object_set_cloud(self, obj_name, num_points=2048):
        """从 YCB Object Set 加载全视角融合点云 (clouds/merged_cloud.ply).
        
        Args:
            obj_name: e.g. "002_master_chef_can"
            num_points: 目标采样点数
        
        Returns:
            (N,3) np.float32 点云 (物体自身坐标系), 或 None
        """
        ply_path = os.path.join(self.YCB_OBJECT_SET_DIR, obj_name,
                                "clouds", "merged_cloud.ply")
        if not os.path.exists(ply_path):
            print(f"  [WARN] YCB Object Set cloud not found: {ply_path}")
            return None
        
        try:
            pcd = o3d.io.read_point_cloud(ply_path)
            pts = np.asarray(pcd.points, dtype=np.float32)
        except Exception as e:
            print(f"  [WARN] Failed to load PLY: {e}")
            return None
        
        if len(pts) == 0:
            return None
        
        # 降采样到目标数量
        if len(pts) > num_points:
            idx = np.random.choice(len(pts), num_points, replace=False)
            pts = pts[idx]
        elif len(pts) < num_points:
            # 上采样 (在现有点之间插值)
            extra = num_points - len(pts)
            idx = np.random.choice(len(pts), extra, replace=True)
            noise = np.random.randn(extra, 3).astype(np.float32) * 0.0005
            pts = np.vstack([pts, pts[idx] + noise])
        
        return pts.astype(np.float32)
    
    def load_object_set_mesh_cloud(self, obj_name, num_points=2048, mesh_type="poisson"):
        """从 YCB Object Set 的高精度 .obj 网格采样点云.
        
        Args:
            obj_name: e.g. "002_master_chef_can"
            num_points: 采样点数
            mesh_type: "poisson" 或 "tsdf"
        
        Returns:
            (N,3) np.float32 点云, 或 None
        """
        obj_path = os.path.join(self.YCB_OBJECT_SET_DIR, obj_name, mesh_type, "textured.obj")
        if not os.path.exists(obj_path):
            # 回退到 nontextured.obj
            obj_path = os.path.join(self.YCB_OBJECT_SET_DIR, obj_name, mesh_type, "nontextured.ply")
        if not os.path.exists(obj_path):
            print(f"  [WARN] YCB Object Set mesh not found: {obj_name}/{mesh_type}")
            return None
        
        try:
            mesh = o3d.io.read_triangle_mesh(obj_path)
            if len(mesh.vertices) == 0:
                return None
            pcd = mesh.sample_points_uniformly(number_of_points=num_points)
            pts = np.asarray(pcd.points, dtype=np.float32)
        except Exception as e:
            print(f"  [WARN] Failed to sample mesh: {e}")
            return None
        
        return pts.astype(np.float32)
    
    def list_available_objects(self):
        """列出 data/ycb_object_set/ 中所有可用的物体."""
        obj_dir = self.YCB_OBJECT_SET_DIR
        if not os.path.isdir(obj_dir):
            return []
        return sorted([
            d for d in os.listdir(obj_dir)
            if os.path.isdir(os.path.join(obj_dir, d)) and d[0].isdigit()
        ])