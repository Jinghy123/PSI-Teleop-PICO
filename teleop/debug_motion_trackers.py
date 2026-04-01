import xrobotoolkit_sdk as xrt
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
import time

# ================= 配置区 =================
WAIST_SN = "PC2310MLK8290297G"  # 腰部 Tracker SN
FOOT_SN = "PC2310MLKA280319G"   # 脚部 Tracker SN

def get_yaw_and_vector(pose):
    """从 pose7 [x,y,z,qx,qy,qz,qw] 中提取 Yaw 和朝向向量"""
    if pose is None or len(pose) < 7:
        return None, None, None

    pos = np.array(pose[:3])
    quat = pose[3:] # qx, qy, qz, qw

    # 转换为旋转对象
    rot = R.from_quat(quat)

    # 计算朝向向量：VR 默认前方通常是 -Z 轴 [0, 0, -1]
    forward_local = np.array([0, 0, -0.6]) # 长度 0.6 米方便观察
    forward_world = rot.apply(forward_local)

    # 提取 Yaw (绕垂直轴 Y 的旋转)
    euler = rot.as_euler('yxz', degrees=True)
    yaw = euler[0]

    return pos, forward_world, yaw

def world_velocity_to_local(velocity_world, quat):
    """
    将世界坐标系的速度转换为tracker局部坐标系

    Args:
        velocity_world: [vx, vy, vz, wx, wy, wz] 世界坐标系
        quat: [qx, qy, qz, qw] tracker的四元数

    Returns:
        v_local: [vx, vy, vz] tracker局部坐标系的线速度
        w_local: [wx, wy, wz] tracker局部坐标系的角速度
    """
    if velocity_world is None or len(velocity_world) < 6:
        return None, None

    # 获取旋转矩阵
    rot = R.from_quat(quat)
    rot_matrix = rot.as_matrix()  # 世界坐标系 -> tracker局部坐标系的旋转矩阵

    # 提取线速度和角速度
    v_world = np.array(velocity_world[:3])
    w_world = np.array(velocity_world[3:])

    # 转换到局部坐标系：v_local = R^T @ v_world
    v_local = rot_matrix.T @ v_world
    w_local = rot_matrix.T @ w_world

    return v_local, w_local

# 初始化 SDK
print("Initializing SDK...")
xrt.init()
time.sleep(1)

# 设置可视化
plt.ion()
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

print(f"正在追踪 Waist ({WAIST_SN}) 和 Foot ({FOOT_SN})... 按 Ctrl+C 停止")
print("Waist 速度说明: vx=前后, vy=左右, vz=上下 (相对于tracker自身坐标系)")
print("Foot Yaw: 只显示与初始值差值大于15度的变化")
print("-" * 80)

# 初始化 yaw 相关变量
initial_foot_yaw = None
current_yaw_diff = 0.0
yaw_threshold = 15.0  # 度数

try:
    while True:
        # 1. 获取数据
        num = xrt.num_motion_data_available()
        all_sns = xrt.get_motion_tracker_serial_numbers()
        all_poses = xrt.get_motion_tracker_pose()
        all_velocities = xrt.get_motion_tracker_velocity()

        waist_pose = None
        waist_velocity = None
        foot_pose = None
        foot_velocity = None

        if WAIST_SN in all_sns:
            idx = all_sns.index(WAIST_SN)
            waist_pose = all_poses[idx]
            waist_velocity = all_velocities[idx]

        if FOOT_SN in all_sns:
            idx = all_sns.index(FOOT_SN)
            foot_pose = all_poses[idx]
            foot_velocity = all_velocities[idx]

        # 2. 处理 Waist 速度
        waist_v_local = None
        if waist_pose is not None and waist_velocity is not None:
            quat = waist_pose[3:]  # [qx, qy, qz, qw]
            waist_v_local, waist_w_local = world_velocity_to_local(waist_velocity, quat)

        # 3. 处理 Foot Yaw
        f_pos, f_fwd, f_yaw = get_yaw_and_vector(foot_pose)

        # 保存第一帧的 yaw
        if f_yaw is not None and initial_foot_yaw is None:
            initial_foot_yaw = f_yaw
            print(f"\n初始 Foot Yaw: {initial_foot_yaw:.1f}°")

        # 计算 yaw 差值
        if f_yaw is not None and initial_foot_yaw is not None:
            yaw_diff = f_yaw - initial_foot_yaw
            # 归一化到 [-180, 180]
            yaw_diff = (yaw_diff + 180) % 360 - 180

            # 只有大于阈值才更新显示的 yaw_diff
            if abs(yaw_diff) > yaw_threshold:
                current_yaw_diff = yaw_diff

        # 4. 打印信息
        waist_vx = waist_v_local[0] if waist_v_local is not None else 0.0
        waist_vy = waist_v_local[1] if waist_v_local is not None else 0.0
        waist_vz = waist_v_local[2] if waist_v_local is not None else 0.0

        # 过滤噪声
        if abs(waist_vx) < 0.3: waist_vx = 0.0
        if abs(waist_vy) < 0.3: waist_vy = 0.0
        if abs(waist_vz) < 0.3: waist_vz = 0.0

        print(f"\rWaist 速度: vx={waist_vx:>6.3f}, vy={waist_vy:>6.3f}, vz={waist_vz:>6.3f} m/s | "
              f"Foot Yaw: {f_yaw:>6.1f}° | Yaw Diff: {current_yaw_diff:>6.1f}° (>15° 才更新)",
              end='', flush=True)

        # 5. 绘图更新
        ax.cla()
        ax.set_xlim([-1.5, 1.5])
        ax.set_ylim([0, 2.0])    # Y 是高度
        ax.set_zlim([-1.5, 1.5])
        ax.set_xlabel('X (Right)')
        ax.set_ylabel('Y (Up)')
        ax.set_zlabel('Z (Back)')

        # 绘制 waist (蓝色)
        if waist_pose is not None:
            w_pos, w_fwd, w_yaw = get_yaw_and_vector(waist_pose)
            if w_pos is not None:
                ax.scatter(w_pos[0], w_pos[1], w_pos[2], color='blue', s=200,
                          label=f'Waist | vx:{waist_vx:.2f}, vy:{waist_vy:.2f}, vz:{waist_vz:.2f}')
                ax.quiver(w_pos[0], w_pos[1], w_pos[2], w_fwd[0], w_fwd[1], w_fwd[2],
                         color='blue', arrow_length_ratio=0.2, linewidth=3)

                # 可视化速度向量
                if waist_v_local is not None and np.linalg.norm(waist_v_local) > 0.01:
                    # 将局部速度转回世界坐标系用于可视化
                    rot = R.from_quat(waist_pose[3:])
                    v_world_vis = rot.apply(waist_v_local) * 0.5  # 缩放用于可视化
                    ax.quiver(w_pos[0], w_pos[1], w_pos[2],
                             v_world_vis[0], v_world_vis[1], v_world_vis[2],
                             color='cyan', arrow_length_ratio=0.3, linewidth=2,
                             label=f'Waist Vel: {np.linalg.norm(waist_v_local):.2f} m/s')

        # 绘制 foot (绿色)
        if f_pos is not None:
            ax.scatter(f_pos[0], f_pos[1], f_pos[2], color='green', s=150,
                      label=f'Foot | Yaw: {f_yaw:.1f}° | Diff: {current_yaw_diff:.1f}°')
            ax.quiver(f_pos[0], f_pos[1], f_pos[2], f_fwd[0], f_fwd[1], f_fwd[2],
                      color='green', arrow_length_ratio=0.2, linewidth=3)

        if waist_pose is not None or foot_pose is not None:
            ax.set_title(f"Waist & Foot Trackers", fontsize=15, color='darkblue')
        else:
            ax.set_title("Searching for Trackers...", fontsize=15, color='red')

        ax.legend()

        # 5. 刷新画布 (非阻塞方式)
        fig.canvas.draw()
        fig.canvas.flush_events()
        time.sleep(0.05)  # 20Hz 更新

except KeyboardInterrupt:
    print("\n停止追踪")
finally:
    xrt.close()
    plt.close()
