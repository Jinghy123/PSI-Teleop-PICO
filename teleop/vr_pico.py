import numpy as np
import time
from scipy.spatial.transform import Rotation as R
import xrobotoolkit_sdk as xrt  # 假设这是你之前的 SDK 包装

from constants_vuer import (
    T_robot_openxr,
    T_to_unitree_hand,
    grd_yup2grd_zup,
    hand2inspire,
    hand2inspire_l_arm,
    hand2inspire_l_finger,
    hand2inspire_r_arm,
    hand2inspire_r_finger,
)
from motion_utils import fast_mat_inv, mat_update

from robot_control.hand_retargeting import HandRetargeting, HandType

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

import threading
import zmq

M_to_unitree_hand = np.array([[0, 1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]])

def pose7_to_mat44(pose7):
    """
    pose7: [x, y, z, qx, qy, qz, qw]
    return: 4x4 np.ndarray
    """
    # 1. 检查数据是否为空或长度不对
    if pose7 is None or len(pose7) != 7:
        return np.eye(4)

    xyz = pose7[:3]
    quat = np.array(pose7[3:]) # qx, qy, qz, qw

    # 2. 检查四元数是否为全零 (Zero Norm)
    if np.all(quat == 0):
        # 如果全零，说明 SDK 还没准备好，返回一个平移正确但旋转为 0 的矩阵
        # 或者直接返回单位阵
        mat = np.eye(4)
        mat[:3, 3] = xyz
        return mat

    # 3. 正常转换
    try:
        mat = np.eye(4)
        rmat = R.from_quat(quat).as_matrix()
        mat[:3, :3] = rmat
        mat[:3, 3] = xyz
        return mat
    except ValueError:
        # 万一还有其他异常情况（比如模长极小），捕获它防止崩溃
        mat = np.eye(4)
        mat[:3, 3] = xyz
        return mat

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

def get_yaw_from_pose(pose):
    """从 pose7 [x,y,z,qx,qy,qz,qw] 中提取 Yaw 角度"""
    if pose is None or len(pose) < 7:
        return None

    quat = pose[3:]  # qx, qy, qz, qw

    # 转换为旋转对象
    rot = R.from_quat(quat)

    # 提取 Yaw (绕垂直轴 Y 的旋转)
    euler = rot.as_euler('yxz', degrees=True)
    yaw = euler[0]

    return yaw


class ManusSkeletonReceiver:

    def __init__(
        self,
        address="tcp://localhost:8000",
        left_glove_sn="85ab6e24",
        right_glove_sn="c152afa7",
    ):
        self.left_glove_sn = left_glove_sn
        self.right_glove_sn = right_glove_sn

        ctx = zmq.Context.instance()
        self.socket = ctx.socket(zmq.PULL)

        self.socket.setsockopt(zmq.CONFLATE, 1)
        self.socket.connect(address)

        self._lock = threading.Lock()
        self._left_xyz = None   # shape (25,3)
        self._right_xyz = None  # shape (25,3)
        self._running = True

        self._prev_left_xyz = None
        self._prev_right_xyz = None


        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
    

    def _detect_activity(self):
        # debug 左手
        if self._prev_left_xyz is not None and self._left_xyz is not None:
            diffs = np.linalg.norm(self._left_xyz - self._prev_left_xyz, axis=1)
            print("LEFT diffs:", np.round(diffs, 4))  # 25 scalars
        self._prev_left_xyz = None if self._left_xyz is None else self._left_xyz.copy()

        # debug 右手
        if self._prev_right_xyz is not None and self._right_xyz is not None:
            diffs = np.linalg.norm(self._right_xyz - self._prev_right_xyz, axis=1)
            # print("RIGHT diffs:", np.round(diffs, 4))
        self._prev_right_xyz = None if self._right_xyz is None else self._right_xyz.copy()


    def _parse_skeleton_176(self, data_176):
        """
        data_176: list[str]，长度 176，第 0 个是 SN，后面 175 个 float:
        25 bones * (x,y,z,qx,qy,qz,qw) = 175
        返回: xyz, shape = (25,3)
        """
        # data_176[0] 是序列号，用来区分左右手
        floats = list(map(float, data_176[1:]))  # 175
        arr = np.asarray(floats, dtype=np.float32).reshape(25, 7)
        xyz = arr[:, :3]  # (25,3)
        return xyz

    def _loop(self):
        while self._running:
            try:
                msg = self.socket.recv()  # 阻塞直到有一条最新
            except zmq.error.ZMQError:
                break

            text = msg.decode("utf-8")
            parts = text.split(",")

            with self._lock:
                if len(parts) == 176:
                    sn = parts[0]
                    xyz = self._parse_skeleton_176(parts)
                    if sn == self.left_glove_sn:
                        self._left_xyz = xyz
                    elif sn == self.right_glove_sn:
                        self._right_xyz = xyz

                elif len(parts) == 352:
                    # 左右手各 176
                    left_parts = parts[0:176]
                    right_parts = parts[176:352]
                    left_sn = left_parts[0]
                    right_sn = right_parts[0]
                    left_xyz = self._parse_skeleton_176(left_parts)
                    right_xyz = self._parse_skeleton_176(right_parts)

                    # 不严格依赖 SN 顺序，按 SN 匹配
                    if left_sn == self.left_glove_sn:
                        self._left_xyz = left_xyz
                    elif left_sn == self.right_glove_sn:
                        self._right_xyz = left_xyz

                    if right_sn == self.left_glove_sn:
                        self._left_xyz = right_xyz
                    elif right_sn == self.right_glove_sn:
                        self._right_xyz = right_xyz
                
                # self._detect_activity()


    def get_latest(self):
        """在 Vuer 每帧 step() 里调用，拿到“当前一帧”的双手 xyz。"""
        with self._lock:
            if self._left_xyz is None or self._right_xyz is None:
                return None, None
            return self._left_xyz.copy(), self._right_xyz.copy()

    def stop(self):
        self._running = False
        try:
            self.socket.close(0)
        except Exception:
            pass



# --- 新增：PICO 数据接收器 ---
class PicoReceiver:
    def __init__(self, left_sn="PC2310MLKB040138G", right_sn="PC2310MLKA280263G", waist_sn = "PC2310MLK8290297G", foot_sn="PC2310MLKA280319G"):
        self.left_sn = left_sn
        self.right_sn = right_sn
        self.waist_sn = waist_sn
        self.foot_sn = foot_sn
        self.waist_warning_printed = False  # 只打印一次腰部tracker警告
        self.T_corr = np.array([
            [-1,  0,  0,  0],
            [ 0,  0, -1,  0],
            [ 0, -1,  0,  0],
            [ 0,  0,  0,  1]
        ])
        self.y_offset = None
        self.target_height = 1.67

        # 初始化 PICO SDK
        try:
            print("[PICO] Initializing PICO SDK...")
            xrt.init()
            print("[PICO] PICO SDK Initialized successfully")
        except Exception as e:
            print(f"[PICO] Init Failed: {e}")
            # 如果初始化失败，可能是因为已经初始化过，尝试继续
            print("[PICO] Continuing with existing SDK connection...")


    def get_latest_matrices(self):
        """获取并返回 head, left, right 的 4x4 矩阵，以及 waist_vx, waist_vz, foot_yaw"""
        # 1. 获取 Head (7-dim)
        head_pose = xrt.get_headset_pose()

        # 2. 获取 Trackers
        num = xrt.num_motion_data_available()
        all_poses = xrt.get_motion_tracker_pose()
        all_sns = xrt.get_motion_tracker_serial_numbers()
        all_velocities = xrt.get_motion_tracker_velocity()


        l_pose, r_pose, w_pose, f_pose = None, None, None, None
        w_velocity, f_velocity = None, None
        for i in range(num):
            if all_sns[i] == self.left_sn:
                l_pose = all_poses[i]
            elif all_sns[i] == self.right_sn:
                r_pose = all_poses[i]
            elif all_sns[i] == self.waist_sn:
                w_pose = all_poses[i]
                w_velocity = all_velocities[i]
            elif all_sns[i] == self.foot_sn:
                f_pose = all_poses[i]
                f_velocity = all_velocities[i]

        # 转换为 4x4 矩阵
        head_mat = pose7_to_mat44(head_pose)
        left_mat = pose7_to_mat44(l_pose) if l_pose else None
        right_mat = pose7_to_mat44(r_pose) if r_pose else None
        waist_mat = pose7_to_mat44(w_pose)

        # Debug: 检查腰部tracker是否被正确识别
        if w_pose is None and not self.waist_warning_printed:
            print(f"\n{'='*80}")
            print(f"[WARNING] Waist tracker (SN: {self.waist_sn}) NOT FOUND!")
            print(f"[IMPACT] Head/hand coordinates will NOT be relative to waist.")
            print(f"[IMPACT] Robot upper body will move when you physically walk around.")
            print(f"[DEBUG] Available trackers: {[all_sns[i] for i in range(num)]}")
            print(f"[SOLUTION] Check if waist tracker is powered on and paired.")
            print(f"{'='*80}\n")
            self.waist_warning_printed = True

        # 计算 waist 的局部速度
        waist_vx, waist_vz = 0.0, 0.0
        if w_pose is not None and w_velocity is not None:
            quat = w_pose[3:]  # [qx, qy, qz, qw]
            v_local, w_local = world_velocity_to_local(w_velocity, quat)
            if v_local is not None:
                waist_vx = v_local[0]
                waist_vz = v_local[2]

        # 提取 foot 的 yaw
        foot_yaw = 0.0
        if f_pose is not None:
            foot_yaw = get_yaw_from_pose(f_pose)
            if foot_yaw is None:
                foot_yaw = 0.0

        if head_mat is not None and self.y_offset is None:
            current_y = head_mat[1, 3]
            if not np.allclose(current_y, 0):
                self.y_offset = self.target_height - current_y
                print(f"Height Calibrated! Original Head Y: {current_y:.3f}, Offset: {self.y_offset:.3f}")

        height_offset = self.y_offset if self.y_offset is not None else 0.0

        if head_mat is not None:
            head_mat[1, 3] += height_offset
            head_mat[0, 3] -= waist_mat[0, 3]
            head_mat[2, 3] -= waist_mat[2, 3]

        # --- Left/Right: 先旋转朝向，再加高度 ---
        if left_mat is not None:
            # 右乘 T_corr 表示在局部坐标系下旋转
            left_mat = left_mat @ self.T_corr
            left_mat[1, 3] += height_offset
            left_mat[0, 3] -= waist_mat[0, 3]
            left_mat[2, 3] -= waist_mat[2, 3]

        if right_mat is not None:
            right_mat = right_mat @ self.T_corr
            right_mat[1, 3] += height_offset
            right_mat[0, 3] -= waist_mat[0, 3]
            right_mat[2, 3] -= waist_mat[2, 3]

        return head_mat, left_mat, right_mat, waist_vx, waist_vz, foot_yaw
        

    def stop(self):
        xrt.close()

# --- 修改后的预处理器 ---
class VuerPreprocessor:
    def __init__(self, pico_receiver=None, manus_receiver=None):
        self.manus_receiver = manus_receiver
        self.pico_receiver = pico_receiver
        # 默认初始位姿
        self.vuer_head_mat = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 1.5], [0, 0, 1, -0.2], [0, 0, 0, 1]]
        )
        self.vuer_right_wrist_mat = np.array(
            [[1, 0, 0, 0.5], [0, 1, 0, 1], [0, 0, 1, -0.5], [0, 0, 0, 1]]
        )

        self.vuer_left_wrist_mat = np.array(
            [[1, 0, 0, -0.5], [0, 1, 0, 1], [0, 0, 1, -0.5], [0, 0, 0, 1]]
        )

        # 创建 HandRetargeting 对象一次，避免每帧都创建（这是性能瓶颈！）
        self.hand_retargeting = HandRetargeting(HandType.UNITREE_DEX3)
        print("[VuerPreprocessor] HandRetargeting initialized (one-time setup)")

        # plt.ion()
        # self.fig_debug = plt.figure(figsize=(6, 6))
        # self.ax_debug = self.fig_debug.add_subplot(111, projection='3d')
        # print("Debug Window Initialized.")
    

    def update_debug_plot(self, head, left, right):
        # Apple Vision Pro
        # +x: right
        # -x: left
        # +y: top
        # -y: down
        # -z: front
        # +z: back

        self.ax_debug.cla()
        
        # 1. 设置固定范围
        self.ax_debug.set_xlim([-1, 1])
        self.ax_debug.set_ylim([-1, 1])
        self.ax_debug.set_zlim([0, 2])
        
        # 放大全局坐标轴标签字体
        self.ax_debug.set_xlabel('X (Side)', fontsize=12, fontweight='bold')
        self.ax_debug.set_ylabel('Y (Front)', fontsize=12, fontweight='bold')
        self.ax_debug.set_zlabel('Z (Up)', fontsize=12, fontweight='bold')

        # 定义一个内部辅助函数，画出显著的 RGB 局部坐标轴
        def draw_heavy_axis(mat, length=0.3):  # length 增加到 0.3 米
            pos = mat[:3, 3]
            # 局部 X, Y, Z 方向向量
            x_dir = mat[:3, 0]
            y_dir = mat[:3, 1]
            z_dir = mat[:3, 2]
            
            # 绘制加粗的 RGB 轴
            # X轴-红色, Y轴-绿色, Z轴-蓝色
            params = {'length': length, 'linewidth': 4, 'arrow_length_ratio': 0.3}
            self.ax_debug.quiver(pos[0], pos[1], pos[2], x_dir[0], x_dir[1], x_dir[2], color='red', **params)
            self.ax_debug.quiver(pos[0], pos[1], pos[2], y_dir[0], y_dir[1], y_dir[2], color='green', **params)
            self.ax_debug.quiver(pos[0], pos[1], pos[2], z_dir[0], z_dir[1], z_dir[2], color='blue', **params)

        # 2. 提取位置
        h_xyz = head[:3, 3]
        l_xyz = left[:3, 3]
        r_xyz = right[:3, 3]

        # 3. 绘制巨大的局部坐标系 (RGB=XYZ)
        draw_heavy_axis(head, length=0.3)
        draw_heavy_axis(left, length=0.25)
        draw_heavy_axis(right, length=0.25)

        # 4. 绘制巨大的散点 (s=300)
        self.ax_debug.scatter(h_xyz[0], h_xyz[1], h_xyz[2], c='red', s=300, edgecolors='black', label='Head')
        self.ax_debug.scatter(l_xyz[0], l_xyz[1], l_xyz[2], c='blue', s=250, edgecolors='black', label='L-Wrist')
        self.ax_debug.scatter(r_xyz[0], r_xyz[1], r_xyz[2], c='green', s=250, edgecolors='black', label='R-Wrist')

        # 5. 绘制醒目的坐标文字
        # 使用 backgroundcolor 让文字在 3D 空间中不被线条遮挡
        text_style = {'fontsize': 11, 'fontweight': 'bold', 'bbox': dict(facecolor='white', alpha=0.7, edgecolor='none')}
        offset = 0.08
        self.ax_debug.text(h_xyz[0]+offset, h_xyz[1], h_xyz[2], f"H: {h_xyz[0]:.2f}, {h_xyz[1]:.2f}, {h_xyz[2]:.2f}", **text_style)
        self.ax_debug.text(l_xyz[0]+offset, l_xyz[1], l_xyz[2], f"L: {l_xyz[0]:.2f}, {l_xyz[1]:.2f}, {l_xyz[2]:.2f}", **text_style)
        self.ax_debug.text(r_xyz[0]+offset, r_xyz[1], r_xyz[2], f"R: {r_xyz[0]:.2f}, {r_xyz[1]:.2f}, {r_xyz[2]:.2f}", **text_style)

        # 6. 加粗连线 (骨架)
        self.ax_debug.plot([h_xyz[0], l_xyz[0]], [h_xyz[1], l_xyz[1]], [h_xyz[2], l_xyz[2]], 'k--', linewidth=2, alpha=0.4)
        self.ax_debug.plot([h_xyz[0], r_xyz[0]], [h_xyz[1], r_xyz[1]], [h_xyz[2], r_xyz[2]], 'k--', linewidth=2, alpha=0.4)

        self.ax_debug.set_title("Bigger & Clearer Pose Debug (RGB=XYZ)", fontsize=14)
        
        # 调整图例大小
        self.ax_debug.legend(loc='upper left', prop={'size': 10})

        plt.draw()
        plt.pause(0.001)


    def process(self):
        import time  # 临时导入用于计时

        # ===== PICO 数据获取 =====
        t_pico_start = time.time()
        p_head, p_left, p_right, waist_vx, waist_vz, foot_yaw = self.pico_receiver.get_latest_matrices()
        # 更新内部矩阵 (替换掉原来从 tv 获取的逻辑)
        self.vuer_head_mat = mat_update(self.vuer_head_mat, p_head)
        if p_left is not None:
            self.vuer_left_wrist_mat = mat_update(self.vuer_left_wrist_mat, p_left)
        if p_right is not None:
            self.vuer_right_wrist_mat = mat_update(self.vuer_right_wrist_mat, p_right)
        t_pico_end = time.time()
        print(f"  [VR] PICO data get: {(t_pico_end - t_pico_start)*1000:.2f}ms")

        # self.update_debug_plot(self.vuer_head_mat, self.vuer_left_wrist_mat, self.vuer_right_wrist_mat)

        # ===== Manus 数据获取 =====
        t_manus_start = time.time()
        if self.manus_receiver is not None:
            manus_left, manus_right = self.manus_receiver.get_latest()
        else:
            manus_left, manus_right = None, None
        t_manus_get = time.time()
        print(f"  [VR] Manus data get: {(t_manus_get - t_manus_start)*1000:.2f}ms")


        # 1. 基底变换 (Y-up to Z-up)
        head_mat = grd_yup2grd_zup @ self.vuer_head_mat @ fast_mat_inv(grd_yup2grd_zup)
        right_wrist_mat = grd_yup2grd_zup @ self.vuer_right_wrist_mat @ fast_mat_inv(grd_yup2grd_zup)
        left_wrist_mat = grd_yup2grd_zup @ self.vuer_left_wrist_mat @ fast_mat_inv(grd_yup2grd_zup)

        # 2. 计算相对于头部的相对位姿 (Retargeting 需要这个)
        # 注意：这里引入了 hand2inspire_l_arm 等偏移矩阵
        rel_left_wrist_mat = (
            fast_mat_inv(head_mat) @ left_wrist_mat @ hand2inspire_l_arm
        )
        rel_right_wrist_mat = (
            fast_mat_inv(head_mat) @ right_wrist_mat @ hand2inspire_r_arm
        )

        # ===== 手指 Retargeting =====
        t_retarget_start = time.time()
        # 3. 处理手指数据 (PICO Tracker 暂时拿不到手指，这里可以保留回退逻辑)
        # 如果你有 Manus 手套，可以继续用 Manus，否则这里需要写默认握拳动作
        left_q_target, right_q_target = np.zeros(7), np.zeros(7)

        if manus_left is not None and manus_right is not None:
            # 使用预先创建的 hand_retargeting 对象（避免每帧创建，性能提升20ms！）
            # 使用 Manus 作为 finger point 源
            left_landmarks = manus_left    # shape (25,3)
            right_landmarks = manus_right  # shape (25,3)
            # print("Using manus as finger tracking")
            # print(
            #     "[MANUS raw tips] thumb", manus_left[24],
            #     " index", manus_left[4],
            #     " middle", manus_left[9],
            # )

            left_hand_vuer_mat = np.concatenate(
                [left_landmarks.copy().T, np.ones((1, left_landmarks.shape[0]))]
            )
            right_hand_vuer_mat = np.concatenate(
                [right_landmarks.copy().T, np.ones((1, right_landmarks.shape[0]))]
            )

            unitree_left_hand = (M_to_unitree_hand @ left_hand_vuer_mat)[0:3, :].T
            unitree_right_hand = (M_to_unitree_hand @ right_hand_vuer_mat)[0:3, :].T

            tip_idx = [24, 5, 10]   # thumb, index, middle

            # 注意: 使用 .copy() 确保后续操作不会修改 unitree_hand 数组本身
            ref_left  = unitree_left_hand[tip_idx].copy()
            ref_right = unitree_right_hand[tip_idx].copy()

            # print("ref_right:", ref_right)

            ref_left[0] *= 1.15
            ref_left[1] *= 1.05
            ref_left[2] *= 0.95

            ref_right[0] *= 1.15
            ref_right[1] *= 1.05
            ref_right[2] *= 0.95

            left_q_target = self.hand_retargeting.left_retargeting.retarget(ref_left)[
                self.hand_retargeting.right_dex_retargeting_to_hardware
            ]
            right_q_target = self.hand_retargeting.right_retargeting.retarget(ref_right)[
                self.hand_retargeting.right_dex_retargeting_to_hardware
            ]

        t_retarget_end = time.time()
        print(f"  [VR] Manus retargeting: {(t_retarget_end - t_retarget_start)*1000:.2f}ms")
        print(f"  [VR] TOTAL (PICO+Manus): {(t_retarget_end - t_pico_start)*1000:.2f}ms")

        # 返回变换后的结果
        return (
            head_mat,
            rel_left_wrist_mat,
            rel_right_wrist_mat,
            left_q_target,
            right_q_target,
            waist_vx,
            waist_vz,
            foot_yaw,
        )
    


# --- 修改后的 Teleop 主类 ---
class VuerTeleop:
    def __init__(self):
        # ... 前面的初始化保持不变 ...

        # 替换数据源：改用 PicoReceiver
        # 显式传入所有tracker的序列号，确保腰部tracker被正确识别（用于相对坐标计算）
        self.pico_receiver = PicoReceiver(
            left_sn="PC2310MLKB040138G",
            right_sn="PC2310MLKA280263G",
            waist_sn="PC2310MLK8290297G",  # 腰部tracker，用于减去世界坐标
            foot_sn="PC2310MLKA280319G"    # 脚部tracker，用于yaw控制
        )

        # 创建 Manus Receiver（用于手指控制）
        self.manus_receiver = ManusSkeletonReceiver(
            address="tcp://localhost:8000",
            left_glove_sn="85ab6e24",
            right_glove_sn="c152afa7",
        )

        # 将 pico_receiver 和 manus_receiver 传给 processor
        self.processor = VuerPreprocessor(
            pico_receiver=self.pico_receiver,
            manus_receiver=self.manus_receiver
        )

        # ... Retargeting 的初始化 ...

    def step(self, full_head=False):
        # 核心逻辑：processor.process 现在会内部处理 PICO 的 7维转4x4矩阵
        head_mat, left_wrist_mat, right_wrist_mat, left_hand_q, right_hand_q, waist_vx, waist_vz, foot_yaw = (
            self.processor.process()
        )

        if full_head:
            head_rmat = head_mat
        else:
            head_rmat = head_mat[:3, :3]

        # 这里的 0.55 偏移是根据你机器人手臂长度做的调整
        left_wrist_mat[2, 3] += 0.55
        right_wrist_mat[2, 3] += 0.55
        left_wrist_mat[0, 3] += 0.05
        right_wrist_mat[0, 3] += 0.05

        # 注意：因为 Tracker 没有手指数据，返回值中的 hand_mat (这里改成了 q pos)
        # 需要在其他地方处理，或者直接传空
        return head_rmat, left_wrist_mat, right_wrist_mat, left_hand_q, right_hand_q, waist_vx, waist_vz, foot_yaw

    def shutdown(self):
        if self.pico_receiver:
            self.pico_receiver.stop()
        if hasattr(self, "manus_receiver") and self.manus_receiver is not None:
            self.manus_receiver.stop()