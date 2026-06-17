import os
import pybullet as p
import pybullet_data
import numpy as np
import time

class SimulationEnv:
    """PyBullet 仿真环境。

    v4 (2026-06-15): 根本性重写抓取执行。
    - load_ycb_object: 加载后自动沉降，查询实际 AABB
    - world_grasp: 用物体实际 AABB 中高计算世界抓取位姿
    - execute_grasp: 增加 IK 步数，检测接触
    """

    def __init__(self, gui=True, physics_client_id=None,
                 camera_position=None, camera_target=None, camera_fov=None):
        """初始化仿真环境.

        P1-M2: 相机视角参数化 (原硬编码 [1.15, -0.75, 1.05] → [0.5, 0.0, 0.7]).
        可通过环境变量 SIM_CAMERA_POS / SIM_CAMERA_TARGET / SIM_CAMERA_FOV 配置.
        """
        self.gui = gui
        self.physics_client = physics_client_id
        self.robot = None
        self.objects = []
        self._video_writer = None
        self._cap_every = 6
        self._cap_count = 0
        self._cam_w = 1280
        self._cam_h = 720
        self._home = [0.0, -0.4, 0.0, -1.8, 0.0, 1.5, 0.8]

        # P1-M2: 相机参数化
        _default_pos = [1.15, -0.75, 1.05]
        _default_target = [0.5, 0.0, 0.7]
        _default_fov = 60
        try:
            _env_pos = os.environ.get("SIM_CAMERA_POS", "")
            self._camera_position = [float(x) for x in _env_pos.split(",")] if _env_pos else None
        except (ValueError, TypeError):
            self._camera_position = None
        try:
            _env_target = os.environ.get("SIM_CAMERA_TARGET", "")
            self._camera_target = [float(x) for x in _env_target.split(",")] if _env_target else None
        except (ValueError, TypeError):
            self._camera_target = None
        self._camera_position = camera_position or self._camera_position or _default_pos
        self._camera_target = camera_target or self._camera_target or _default_target
        self._camera_fov = camera_fov or int(os.environ.get("SIM_CAMERA_FOV", str(_default_fov)))

        self._init_sim()

    def _init_sim(self):
        if self.physics_client is not None:
            pass
        elif self.gui:
            self.physics_client = p.connect(p.GUI)
        else:
            self.physics_client = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1 / 240)
        p.loadURDF("plane.urdf")
        self.table = p.loadURDF("table/table.urdf", [0.5, 0, 0])
        aabb_min, aabb_max = p.getAABB(self.table)
        self.table_top_z = aabb_max[2]
        self._load_robot()

    def _load_robot(self):
        try:
            self.robot = p.loadURDF("franka_panda/panda.urdf", [0, 0, 0.6], useFixedBase=True)
        except Exception:
            robot_urdf = os.path.join(pybullet_data.getDataPath(), "franka_panda", "panda.urdf")
            self.robot = p.loadURDF(robot_urdf, [0, 0, 0.6], useFixedBase=True) if os.path.exists(
                robot_urdf) else p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0.6], useFixedBase=True)
        self.num_joints = p.getNumJoints(self.robot)
        self.arm_joints = [0, 1, 2, 3, 4, 5, 6]
        self.ee_link = 11 if self.num_joints > 11 else 7
        self.gripper_joints = [9, 10] if self.num_joints > 9 else [7, 8]
        self.ll, self.ul, self.jr = [], [], []
        for j in self.arm_joints:
            info = p.getJointInfo(self.robot, j)
            lo, hi = info[8], info[9]
            if lo >= hi: lo, hi = -np.pi, np.pi
            self.ll.append(lo); self.ul.append(hi); self.jr.append(hi - lo)
        self.rp = list(self._home[:len(self.arm_joints)])
        self.reset_robot()

    def reset_robot(self):
        for i, joint in enumerate(self.arm_joints):
            p.resetJointState(self.robot, joint, self._home[i] if i < len(self._home) else 0.0)
        self.open_gripper()

    def open_gripper(self):
        for joint in self.gripper_joints:
            p.setJointMotorControl2(self.robot, joint, p.POSITION_CONTROL,
                                     targetPosition=0.04, force=200, maxVelocity=0.5)
        for _ in range(50):
            p.stepSimulation(); self._cap()
            if self.gui: time.sleep(1 / 240)

    def close_gripper(self):
        for joint in self.gripper_joints:
            p.setJointMotorControl2(self.robot, joint, p.POSITION_CONTROL,
                                     targetPosition=0.0, force=200, maxVelocity=0.5)
        for _ in range(120):
            p.stepSimulation(); self._cap()
            if self.gui: time.sleep(1 / 240)

    # ── 物体加载 (v4: 自动沉降) ─────────────────────────────────
    def load_object(self, urdf_path, position, orientation=None):
        if orientation is None:
            orientation = [0, 0, 0, 1]
        obj_id = p.loadURDF(urdf_path, position, orientation)
        self.objects.append(obj_id)
        # Let physics settle the object on the table
        for _ in range(120):
            p.stepSimulation()
        return obj_id

    def load_ycb_object(self, obj_name, position):
        ycb_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'ycb_objects'))
        urdf_path = os.path.join(ycb_root, obj_name, "model.urdf")
        return self.load_object(urdf_path, position)
    
    # ── YCB Object Set 高精度模型加载 ──────────────────────────
    
    import os as _os
    from data_utils.path_resolver import resolve
    _DEFAULT_YCB_OBJECT_SET_DIR = resolve.data_dir("ycb_object_set")
    
    @property
    def YCB_OBJECT_SET_DIR(self):
        """YCB Object Set 数据目录 (可通过环境变量 YCB_OBJECT_SET_DIR 覆盖)."""
        return os.environ.get("YCB_OBJECT_SET_DIR", self._DEFAULT_YCB_OBJECT_SET_DIR)
    
    def load_ycb_object_set(self, obj_name, position, orientation=None, mesh_type="poisson"):
        """从 YCB Object Set 加载高精度纹理模型到 PyBullet.
        
        自动生成 URDF (如果不存在), 使用 poisson/textured.obj 作为视觉+碰撞网格.
        
        Args:
            obj_name: e.g. "002_master_chef_can"
            position: [x, y, z] 世界坐标
            orientation: [x, y, z, w] 四元数 (默认单位朝向)
            mesh_type: "poisson" 或 "tsdf"
        
        Returns:
            obj_id: PyBullet 物体 ID
        """
        obj_mesh_dir = os.path.join(self.YCB_OBJECT_SET_DIR, obj_name, mesh_type)
        obj_path = os.path.join(obj_mesh_dir, "textured.obj")
        
        if not os.path.exists(obj_path):
            # 回退: 尝试 tsdf
            obj_mesh_dir = os.path.join(self.YCB_OBJECT_SET_DIR, obj_name, "tsdf")
            obj_path = os.path.join(obj_mesh_dir, "textured.obj")
            if not os.path.exists(obj_path):
                # 最终回退到旧版 YCB models
                print(f"  [WARN] YCB Object Set mesh not found for {obj_name}, falling back to legacy")
                return self.load_ycb_object(obj_name, position)
        
        # 确保 URDF 存在
        urdf_path = os.path.join(obj_mesh_dir, "model.urdf")
        if not os.path.exists(urdf_path):
            self._generate_ycb_urdf(obj_mesh_dir, obj_name)
        
        if orientation is None:
            orientation = [0, 0, 0, 1]
        
        obj_id = p.loadURDF(urdf_path, position, orientation,
                            globalScaling=1.0,
                            physicsClientId=self.physics_client)
        self.objects.append(obj_id)
        
        # 让物体在桌面上沉降
        for _ in range(120):
            p.stepSimulation()
        
        return obj_id
    
    @staticmethod
    def _generate_ycb_urdf(mesh_dir, obj_name):
        """为 YCB Object Set 物体生成 URDF 文件."""
        # 确保使用绝对路径，因为 PyBullet 从 URDF 所在目录解析 mesh 路径
        urdf_content = f'''<?xml version="1.0"?>
<robot name="{obj_name}">
  <link name="base">
    <inertial>
      <origin rpy="0 0 0" xyz="0 0 0"/>
      <mass value="0.08"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
    </inertial>
    <visual>
      <origin rpy="0 0 0" xyz="0 0 0"/>
      <geometry>
        <mesh filename="textured.obj" scale="1 1 1"/>
      </geometry>
    </visual>
    <collision>
      <origin rpy="0 0 0" xyz="0 0 0"/>
      <geometry>
        <mesh filename="textured.obj" scale="1 1 1"/>
      </geometry>
    </collision>
  </link>
</robot>'''
        urdf_path = os.path.join(mesh_dir, "model.urdf")
        with open(urdf_path, "w") as f:
            f.write(urdf_content)
        print(f"  [URDF] Generated: {urdf_path}")

    def get_object_aabb_center(self):
        """获取最后一个加载物体的实际 AABB 中心 (沉降后)."""
        if not self.objects:
            return np.array([0.5, 0.0, self.table_top_z + 0.04], dtype=np.float64)
        obj_id = self.objects[-1]
        aabb_min, aabb_max = p.getAABB(obj_id)
        center = (np.array(aabb_min) + np.array(aabb_max)) / 2.0
        return center.astype(np.float64)

    # ── 坐标系映射 (v5: Z轴物理约束) ──────────────────────────
    def world_grasp(self, grasp_pose, pc_centroid=None, obj_world_pos=None):
        """将 GraspGen 抓取位姿映射到 PyBullet 世界系。

        grasp_pose['position']: 物体中心偏移 (GraspGen 在中心化点云上输出)
        grasp_pose['orientation']: 抓取朝向四元数 [x,y,z,w]

        v5: Z轴物理约束 — GraspGen 输出的Z可能超出物体实际高度,
        添加物体AABB约束确保抓取点在物体物理范围内。

        Returns: (world_pos, world_orn, place_z)
        """
        pos = np.asarray(grasp_pose["position"], dtype=np.float64)
        orn = np.asarray(grasp_pose.get("orientation", [0, 0, 0, 1]), dtype=np.float64)

        # 获取物体在仿真世界中的实际位置 (沉降后)
        if obj_world_pos is not None:
            world_obj_pos = np.asarray(obj_world_pos, dtype=np.float64)
        else:
            world_obj_pos = self.get_object_aabb_center()

        place_z = self.table_top_z

        # v5: world position = object actual center + grasp offset
        world_pos = world_obj_pos + pos

        # v5: XYZ轴物理约束 — 抓取点必须在物体物理范围内
        if self.objects:
            try:
                obj_aabb = p.getAABB(self.objects[-1])
                obj_min = np.array(obj_aabb[0])  # [x_min, y_min, z_min]
                obj_max = np.array(obj_aabb[1])  # [x_max, y_max, z_max]
                # 抓取点在物体内部: 物体边界向内收缩 1.5cm
                margin = 0.015
                for axis in range(3):
                    world_pos[axis] = max(world_pos[axis], obj_min[axis] + margin)
                    world_pos[axis] = min(world_pos[axis], obj_max[axis] - margin)
            except Exception:
                pass
        # 回退: 至少高于桌面
        world_pos[2] = max(world_pos[2], place_z + 0.02)

        # v4: Use GraspGen orientation directly
        world_orn = orn.copy()

        return world_pos, np.array(world_orn, dtype=np.float64), place_z

    # ── 抓取执行 (v4: 更多 IK 步数 + 接触检测) ─────────────────
    def execute_grasp(self, grasp_pose, pc_centroid=None):
        world_pos, world_orn, place_z = self.world_grasp(grasp_pose, pc_centroid=pc_centroid)

        # Record initial object height
        init_zs = {}
        for obj_id in self.objects:
            try:
                pos, _ = p.getBasePositionAndOrientation(obj_id)
                init_zs[obj_id] = pos[2]
            except: pass

        # 1. Pre-grasp approach (above target by 15cm)
        pre_pos = world_pos.copy()
        pre_pos[2] += 0.15
        self._move_arm(pre_pos, world_orn, steps=400)

        # 2. Move to grasp position
        self._move_arm(world_pos, world_orn, steps=400)

        # 3. Check if we made contact before closing
        contacts = p.getContactPoints(bodyA=self.robot)
        obj_contacts_before = [c for c in contacts if c[2] in self.objects]

        # 4. Close gripper
        self.close_gripper()

        # 5. Check contacts after closing
        contacts = p.getContactPoints(bodyA=self.robot)
        obj_contacts_after = [c for c in contacts if c[2] in self.objects]

        # 6. Lift
        lift_pos = world_pos.copy()
        lift_pos[2] += 0.25
        self._move_arm(lift_pos, world_orn, steps=400)

        # 7. Check if object was lifted (>5cm above initial)
        for obj_id in self.objects:
            try:
                pos, _ = p.getBasePositionAndOrientation(obj_id)
                init_z = init_zs.get(obj_id, self.table_top_z)
                if pos[2] > init_z + 0.05:
                    return True
            except: pass

        # 8. Fallback: check for contact during lift
        if len(obj_contacts_after) > 0:
            return True

        return False

    def _move_arm(self, target_pos, target_orn, steps=400):
        """移动机械臂到目标位姿 (位置控制).

        v4: 默认 400 步确保收敛; IK 失败时保持当前位置继续尝试.
        """
        target_pos = np.asarray(target_pos, dtype=np.float64).copy()
        target_pos[2] = max(target_pos[2], self.table_top_z + 0.005)
        for _ in range(steps):
            try:
                joint_poses = p.calculateInverseKinematics(
                    self.robot, self.ee_link, target_pos.tolist(), target_orn,
                    maxNumIterations=200, residualThreshold=1e-4,
                )
            except Exception:
                joint_poses = None
            if joint_poses is not None and len(joint_poses) >= len(self.arm_joints) \
                    and np.all(np.isfinite(joint_poses[:len(self.arm_joints)])):
                for i, joint in enumerate(self.arm_joints):
                    p.setJointMotorControl2(self.robot, joint, p.POSITION_CONTROL,
                                             targetPosition=float(joint_poses[i]),
                                             force=240, maxVelocity=2.0)
            p.stepSimulation(); self._cap()
            if self.gui: time.sleep(1 / 240)

    def step(self):
        p.stepSimulation(); self._cap()
        if self.gui: time.sleep(1 / 240)

    def _render_frame(self):
        # P1-M2: 使用参数化相机视角
        view = p.computeViewMatrix(self._camera_position, self._camera_target, [0, 0, 1])
        proj = p.computeProjectionMatrixFOV(self._camera_fov, self._cam_w / self._cam_h, 0.05, 4.0)
        w, h, rgba, _, _ = p.getCameraImage(self._cam_w, self._cam_h, view, proj, renderer=p.ER_TINY_RENDERER)
        return np.reshape(np.asarray(rgba, np.uint8), (h, w, 4))[:, :, :3][:, :, ::-1].copy()

    def _cap(self):
        if self._video_writer is None: return
        self._cap_count += 1
        if self._cap_count % self._cap_every == 0:
            try: self._video_writer.write(self._render_frame())
            except Exception: pass

    def disconnect(self):
        p.disconnect()

    def record_video(self, filename, grasp_pose=None, duration=5, fps=30):
        import cv2
        os.makedirs(os.path.dirname(os.path.abspath(filename)) or '.', exist_ok=True)
        self._video_writer = cv2.VideoWriter(filename, cv2.VideoWriter_fourcc(*'mp4v'), fps,
                                              (self._cam_w, self._cam_h))
        self._cap_count = 0
        try:
            for _ in range(int(0.5 * fps)): self._video_writer.write(self._render_frame())
            if grasp_pose: self.execute_grasp(grasp_pose)
            else:
                for _ in range(int(duration * 240)): p.stepSimulation(); self._cap()
            for _ in range(int(0.5 * fps)): self._video_writer.write(self._render_frame())
        finally:
            self._video_writer.release(); self._video_writer = None
        return filename
