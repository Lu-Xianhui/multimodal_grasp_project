import pybullet as p
import pybullet_data
import numpy as np
import time

class SimulationEnv:
    """PyBullet 仿真环境"""
    def __init__(self, gui=True):
        """
        Args:
            gui: 是否显示图形界面
        """
        self.gui = gui
        self.physics_client = None
        self.robot = None
        self.objects = []
        self._init_sim()
    
    def _init_sim(self):
        """初始化仿真环境"""
        if self.gui:
            self.physics_client = p.connect(p.GUI)
        else:
            self.physics_client = p.connect(p.DIRECT)
        
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1/240)
        
        # 加载地面
        p.loadURDF("plane.urdf")
        
        # 加载桌面
        table_urdf = "table/table.urdf"
        table_pos = [0.5, 0, 0]
        self.table = p.loadURDF(table_urdf, table_pos)
        
        # 加载机械臂（例如 Panda）
        self._load_robot()
    
    def _load_robot(self):
        """加载机械臂模型（使用 PyBullet 自带的 Panda 模型）"""
        try:
            robot_urdf = "franka_panda/panda.urdf"
            robot_pos = [0, 0, 0.6]
            self.robot = p.loadURDF(robot_urdf, robot_pos, useFixedBase=True)
        except:
            # PyBullet 自带 franka 模型路径可能不同，尝试另一个路径
            import os
            robot_urdf = os.path.join(pybullet_data.getDataPath(), "franka_panda", "panda.urdf")
            if os.path.exists(robot_urdf):
                self.robot = p.loadURDF(robot_urdf, [0, 0, 0.6], useFixedBase=True)
            else:
                # 使用 KUKA 作为备选
                self.robot = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0.6], useFixedBase=True)
                print("使用 KUKA iiwa 机械臂（Panda 不可用）")
        
        # 记录关节索引
        self.num_joints = p.getNumJoints(self.robot)
        self.arm_joints = [0, 1, 2, 3, 4, 5, 6]  # 7 个关节
        self.gripper_joints = [9, 10] if self.num_joints > 9 else [7, 8]
        
        # 重置到初始姿势
        self.reset_robot()
    
    def reset_robot(self):
        """重置机械臂到初始姿势"""
        for joint in self.arm_joints:
            p.resetJointState(self.robot, joint, 0.0)
        # 打开夹爪
        self.open_gripper()
    
    def open_gripper(self):
        """打开夹爪"""
        for joint in self.gripper_joints:
            p.setJointMotorControl2(self.robot, joint, p.POSITION_CONTROL, targetPosition=0.04)
        for _ in range(50):
            p.stepSimulation()
            if self.gui:
                time.sleep(1/240)
    
    def close_gripper(self):
        """闭合夹爪"""
        for joint in self.gripper_joints:
            p.setJointMotorControl2(self.robot, joint, p.POSITION_CONTROL, targetPosition=0.0)
        for _ in range(50):
            p.stepSimulation()
            if self.gui:
                time.sleep(1/240)
    
    def load_object(self, urdf_path, position, orientation=None):
        """
        加载物体 URDF 模型。
        Args:
            urdf_path: URDF 文件路径（或 YCB 物体名称）
            position: [x, y, z]
            orientation: 四元数 [x, y, z, w]，默认无旋转
        Returns:
            object_id
        """
        if orientation is None:
            orientation = [0, 0, 0, 1]
        obj_id = p.loadURDF(urdf_path, position, orientation)
        self.objects.append(obj_id)
        return obj_id
    
    def load_ycb_object(self, obj_name, position):
        """加载 YCB 物体（假设已下载到本地）"""
        urdf_path = f"ycb_objects/{obj_name}/model.urdf"
        return self.load_object(urdf_path, position)
    
    def execute_grasp(self, grasp_pose, max_steps=500):
        """
        执行抓取动作。
        Args:
            grasp_pose: dict, 包含 'position' 和 'orientation'
            max_steps: 最大仿真步数
        Returns:
            success: bool, 抓取是否成功（简单检测）
        """
        target_pos = grasp_pose['position']
        target_orn = grasp_pose['orientation']  # 四元数
        
        # 1. 移动机械臂到预抓取位置（略高于目标）
        pre_pos = target_pos + np.array([0, 0, 0.1])
        self._move_arm(pre_pos, target_orn, steps=200)
        
        # 2. 下降到抓取位置
        self._move_arm(target_pos, target_orn, steps=200)
        
        # 3. 闭合夹爪
        self.close_gripper()
        
        # 4. 提起物体
        lift_pos = target_pos + np.array([0, 0, 0.2])
        self._move_arm(lift_pos, target_orn, steps=200)
        
        # 简单检测：检查是否有物体被夹住（通过检查夹爪与物体的接触）
        success = self._check_grasp_success()
        return success
    
    def _move_arm(self, target_pos, target_orn, steps=100):
        """移动机械臂末端到目标位姿（使用逆运动学）"""
        for _ in range(steps):
            # 计算逆运动学
            joint_poses = p.calculateInverseKinematics(
                self.robot, 6, target_pos, target_orn,
                maxNumIterations=100, residualThreshold=1e-5
            )
            # 控制关节
            for i, joint in enumerate(self.arm_joints):
                p.setJointMotorControl2(
                    self.robot, joint, p.POSITION_CONTROL,
                    targetPosition=joint_poses[i]
                )
            p.stepSimulation()
            if self.gui:
                time.sleep(1/240)
    
    def _check_grasp_success(self):
        """简单检测抓取成功：检查夹爪是否与任何物体接触"""
        # 获取夹爪链接的接触点
        contacts = p.getContactPoints(bodyA=self.robot, linkIndexA=11)  # 假设 11 是夹爪链接
        if len(contacts) > 0:
            for contact in contacts:
                if contact[2] in self.objects:  # 接触物体是加载的物体之一
                    return True
        return False
    
    def step(self):
        """单步仿真"""
        p.stepSimulation()
        if self.gui:
            time.sleep(1/240)
    
    def disconnect(self):
        """断开连接"""
        p.disconnect()
    
    def record_video(self, filename, duration=5, fps=30):
        """录制仿真视频（需要 pybullet 的日志记录功能）"""
        # 此处省略具体实现，可使用 p.startStateLogging
        pass

# 示例用法
if __name__ == '__main__':
    env = SimulationEnv(gui=True)
    # 加载一个 YCB 物体
    env.load_ycb_object("003_cracker_box", position=[0.5, 0, 0.65])
    # 模拟抓取位姿
    grasp_pose = {
        'position': np.array([0.5, 0, 0.65]),
        'orientation': np.array([0, 0, 0, 1])
    }
    success = env.execute_grasp(grasp_pose)
    print(f"抓取成功: {success}")
    time.sleep(2)
    env.disconnect()