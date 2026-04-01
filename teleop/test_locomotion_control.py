import xrobotoolkit_sdk as xrt
import numpy as np
from scipy.spatial.transform import Rotation as R
from collections import deque
import time

# ================= 配置区 =================
WAIST_SN = "PC2310MLK8290297G"  # 腰部
FOOT_LEFT_SN = "PC2310MLKA280319G"  # 左脚（请替换成你的）
FOOT_RIGHT_SN = "PC2310MLKB040761G"  # 右脚（请替换成你的）

# 平滑窗口
YAW_SMOOTH_WINDOW = 3  # yaw角度平滑窗口大小（减小以提高响应速度）

class LocomotionEstimator:
    def __init__(self):
        # 位置历史（用于差分计算速度）
        self.prev_foot_center_pos = None
        self.prev_time = None

        # yaw平滑队列
        self.yaw_history = deque(maxlen=YAW_SMOOTH_WINDOW)

    def get_yaw_from_quat(self, quat):
        """从四元数提取yaw角（度）"""
        rot = R.from_quat(quat)  # [qx, qy, qz, qw]
        euler = rot.as_euler('yxz', degrees=True)
        return euler[0]  # yaw

    def smooth_yaw(self, yaw):
        """平滑yaw角度（处理-180/180跳变）"""
        self.yaw_history.append(yaw)

        if len(self.yaw_history) < 2:
            return yaw

        # 处理角度跳变：如果相邻角度差>180度，说明跨越了-180/180边界
        yaws = list(self.yaw_history)
        for i in range(1, len(yaws)):
            diff = yaws[i] - yaws[i-1]
            if diff > 180:
                yaws[i] -= 360
            elif diff < -180:
                yaws[i] += 360

        return np.mean(yaws)

    def get_body_yaw_from_feet(self, left_pos, right_pos):
        """
        从双脚位置计算身体朝向yaw（更robust）

        原理：
        - 双脚连线 = 身体的左右方向
        - 垂直于连线的方向 = 身体的前后方向
        - 只有当双脚位置关系改变时，yaw才会改变
        - 不受头部、上身转动影响
        """
        # 双脚连线向量（左脚指向右脚）
        foot_line = right_pos - left_pos

        # 只取XZ平面的分量（忽略高度差）
        foot_line_xz = np.array([foot_line[0], 0, foot_line[2]])

        # 归一化
        if np.linalg.norm(foot_line_xz) < 0.01:
            return None  # 双脚重叠，无法计算

        foot_line_xz = foot_line_xz / np.linalg.norm(foot_line_xz)

        # 身体前方 = 垂直于双脚连线的方向（右手系，逆时针90度）
        # 如果双脚连线是[x, 0, z]，那么前方是[-z, 0, x]
        forward = np.array([-foot_line_xz[2], 0, foot_line_xz[0]])

        # 计算yaw角度
        yaw_rad = np.arctan2(forward[0], forward[2])  # atan2(x, z)
        yaw_deg = np.degrees(yaw_rad)

        return yaw_deg

    def estimate_robust(self, foot_left_pose, foot_right_pose):
        """
        Robust方案：完全基于双脚数据
        - 平移速度：双脚中点位置差分
        - 转向yaw：从双脚连线计算身体朝向

        优点：
        - 不受头部/上身转动影响
        - 只有真正移动双脚才会让机器人动
        - 下蹲/起立不影响
        """
        if foot_left_pose is None or foot_right_pose is None:
            return None, None, None

        current_time = time.time()

        # 1. 计算双脚中点位置
        left_pos = np.array(foot_left_pose[:3])
        right_pos = np.array(foot_right_pose[:3])
        foot_center_pos = (left_pos + right_pos) / 2.0

        # 2. 从双脚位置计算身体朝向yaw
        yaw_raw = self.get_body_yaw_from_feet(left_pos, right_pos)
        if yaw_raw is None:
            return None, None, None

        yaw_smooth = self.smooth_yaw(yaw_raw)

        # 3. 通过双脚中点位置差分计算速度（世界坐标系）
        velocity_world = np.zeros(3)
        if self.prev_foot_center_pos is not None and self.prev_time is not None:
            dt = current_time - self.prev_time
            if dt > 0.001:
                velocity_world = (foot_center_pos - self.prev_foot_center_pos) / dt

        # 4. 将速度转换到以身体朝向为准的局部坐标系
        # 局部坐标系：x=前后（身体朝向），z=左右
        yaw_rad = np.radians(yaw_smooth)
        cos_yaw = np.cos(yaw_rad)
        sin_yaw = np.sin(yaw_rad)

        # 旋转矩阵（绕Y轴旋转yaw角）
        vx_local = velocity_world[0] * cos_yaw + velocity_world[2] * sin_yaw  # 前后
        vz_local = -velocity_world[0] * sin_yaw + velocity_world[2] * cos_yaw  # 左右

        # 更新历史
        self.prev_foot_center_pos = foot_center_pos
        self.prev_time = current_time

        return vx_local, vz_local, yaw_smooth


def main():
    print("初始化 SDK...")
    xrt.init()
    time.sleep(1)

    estimator = LocomotionEstimator()

    print("\n开始测试 Robust 运动控制参数提取...")
    print("=" * 80)
    print("方案: 完全基于双脚数据")
    print("  - 平移速度: 双脚中点位置差分")
    print("  - 转向yaw: 从双脚连线计算身体朝向")
    print("=" * 80)
    print("\n请测试以下动作（观察是否符合预期）：")
    print("1. 原地不动 → vx=vz=0, yaw不变")
    print("2. 原地转头/转腰 → vx=vz=0, yaw不变 ✓")
    print("3. 向前走 → vx>0, vz≈0")
    print("4. 向左/右侧移 → vx≈0, vz!=0")
    print("5. 原地转身（双脚转动） → vx=vz≈0, yaw变化 ✓")
    print("6. 边走边转 → vx和yaw同时变化")
    print("7. 下蹲/起立 → vx=vz=0, yaw不变 ✓")
    print("-" * 80)

    try:
        while True:
            # 获取所有tracker数据
            all_sns = xrt.get_motion_tracker_serial_numbers()
            all_poses = xrt.get_motion_tracker_pose()

            # 提取双脚tracker
            foot_left_pose = None
            foot_right_pose = None

            for i, sn in enumerate(all_sns):
                if sn == FOOT_LEFT_SN:
                    foot_left_pose = all_poses[i]
                elif sn == FOOT_RIGHT_SN:
                    foot_right_pose = all_poses[i]

            # Robust方案：完全基于双脚
            vx, vz, yaw = estimator.estimate_robust(foot_left_pose, foot_right_pose)

            # 过滤噪声（绝对值小于阈值置0）
            def filter_noise(v, threshold=0.02):  # 降低阈值，更敏感
                if v is None:
                    return 0.0
                return v if abs(v) > threshold else 0.0

            if vx is not None:
                vx_f = filter_noise(vx)
                vz_f = filter_noise(vz)
                speed = np.sqrt(vx_f**2 + vz_f**2)

                # 改成换行打印，更容易看到变化
                print(f"vx={vx:>7.4f} → {vx_f:>7.4f} | "
                      f"vz={vz:>7.4f} → {vz_f:>7.4f} | "
                      f"speed={speed:>6.3f} | yaw={yaw:>7.2f}°")

            time.sleep(0.1)  # 10Hz，降低刷新率便于观察

    except KeyboardInterrupt:
        print("\n\n停止测试")
    finally:
        xrt.close()


if __name__ == "__main__":
    main()
