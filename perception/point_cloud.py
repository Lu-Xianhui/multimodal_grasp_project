import numpy as np
import cv2
import open3d as o3d

class PointCloudExtractor:
    """从 RGB-D 图像中提取点云"""
    def __init__(self, camera_intrinsic=None, depth_scale=1000.0):
        """
        Args:
            camera_intrinsic: 相机内参矩阵 (3x3)，默认使用 Intel RealSense D435 参数
            depth_scale: 深度图缩放因子（毫米转米）
        """
        if camera_intrinsic is None:
            # 默认内参（假设图像尺寸为 640x480）
            self.camera_intrinsic = np.array([[525.0, 0, 319.5],
                                              [0, 525.0, 239.5],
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
    
    def save_ply(self, points, filename):
        """保存点云为 PLY 文件"""
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        o3d.io.write_point_cloud(filename, pcd)
        print(f"点云已保存至 {filename}")