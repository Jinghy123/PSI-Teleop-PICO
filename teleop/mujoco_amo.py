# -----------------------------------------------------------------------------
# Copyright [2025] [Jialong Li, Xuxin Cheng, Tianshu Huang, Xiaolong Wang]

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# This script is based on an initial draft generously provided by Zixuan Chen.
# -----------------------------------------------------------------------------

import types
import numpy as np
import mujoco, mujoco_viewer
import glfw
from collections import deque
import torch

import time

# from vr import VuerTeleop
from vr_pico import VuerTeleop

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

import os
import sys

from robot_control.robot_arm import G1_29_ArmController, H1_2_ArmController
from robot_control.robot_arm_ik import G1_29_ArmIK, H1_2_ArmIK
from robot_control.robot_hand_inspire import Inspire_Controller
from robot_control.robot_hand_unitree import Dex3_1_Controller

from constants import *
from multi_target_ik_simplified import PinkIKSolver

from robot_control.robot_body_ik import G1_29_BodyIK

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

# 禁用 Pink IK / Pinocchio 库的关节限位 WARNING（后处理会修正这些值）
import logging
logging.getLogger().setLevel(logging.ERROR)  # 只显示 ERROR 及以上级别，忽略 WARNING
print("[INFO] Disabled joint limit warnings from Pink IK library")


def quatToEuler(quat):
    eulerVec = np.zeros(3)
    qw = quat[0] 
    qx = quat[1] 
    qy = quat[2]
    qz = quat[3]
    # roll (x-axis rotation)
    sinr_cosp = 2 * (qw * qx + qy * qz)
    cosr_cosp = 1 - 2 * (qx * qx + qy * qy)
    eulerVec[0] = np.arctan2(sinr_cosp, cosr_cosp)

    # pitch (y-axis rotation)
    sinp = 2 * (qw * qy - qz * qx)
    if np.abs(sinp) >= 1:
        eulerVec[1] = np.copysign(np.pi / 2, sinp)  # use 90 degrees if out of range
    else:
        eulerVec[1] = np.arcsin(sinp)

    # yaw (z-axis rotation)
    siny_cosp = 2 * (qw * qz + qx * qy)
    cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
    eulerVec[2] = np.arctan2(siny_cosp, cosy_cosp)
    
    return eulerVec

def _key_callback(self, window, key, scancode, action, mods):
    if action != glfw.PRESS:
        return
    if key == glfw.KEY_S:
        self.commands[0] -= 0.05
    elif key == glfw.KEY_W:
        self.commands[0] += 0.05
    elif key == glfw.KEY_A:
        self.commands[1] += 0.1
    elif key == glfw.KEY_D:
        self.commands[1] -= 0.1
    elif key == glfw.KEY_Q:
        self.commands[2] += 0.05
    elif key == glfw.KEY_E:
        self.commands[2] -= 0.05
    elif key == glfw.KEY_Z:
        self.commands[3] += 0.05
    elif key == glfw.KEY_X:
        self.commands[3] -= 0.05
    elif key == glfw.KEY_J:
        self.commands[4] += 0.1
    elif key == glfw.KEY_U:
        self.commands[4] -= 0.1
    elif key == glfw.KEY_K:
        self.commands[5] += 0.05
    elif key == glfw.KEY_I:
        self.commands[5] -= 0.05
    elif key == glfw.KEY_L:
        self.commands[6] += 0.05
    elif key == glfw.KEY_O:
        self.commands[6] -= 0.1
    elif key == glfw.KEY_T:
        self.commands[7] = not self.commands[7]
        if self.commands[7]:
            print("Toggled arm control ON")
        else:
            print("Toggled arm control OFF")
    elif key == glfw.KEY_ESCAPE:
        print("Pressed ESC")
        print("Quitting.")
        glfw.set_window_should_close(self.window, True)
        return
    print(
        f"vx: {self.commands[0]:<{8}.2f}"
        f"vy: {self.commands[2]:<{8}.2f}"
        f"yaw: {self.commands[1]:<{8}.2f}"
        f"height: {(0.75 + self.commands[3]):<{8}.2f}"
        f"torso yaw: {self.commands[4]:<{8}.2f}"
        f"torso pitch: {self.commands[5]:<{8}.2f}"
        f"torso roll: {self.commands[6]:<{8}.2f}"
    )

class HumanoidEnv:
    def __init__(self, policy_jit, robot_type="g1", device="cuda"):
        self.robot_type = robot_type
        self.device = device
        # self.teleoperator = VuerTeleop("inspire_hand.yml", None)
        self.teleoperator = VuerTeleop()

        self.arm_ik = G1_29_ArmIK(Visualization=False)

        self.body_ik = G1_29_BodyIK(Visualization=False)
        
        if robot_type == "g1":
            model_path = "g1_wrist.xml"
            self.stiffness = np.array([
                150, 150, 150, 300, 80, 20,
                150, 150, 150, 300, 80, 20,
                400, 400, 400,
                100, 100, 100, 100, 30, 30, 30,
                100, 100, 100, 100, 30, 30, 30,
            ])
            self.damping = np.array([
                2, 2, 2, 4, 2, 1,
                2, 2, 2, 4, 2, 1,
                15, 15, 15,
                7.5, 7.5, 7.5, 7.5, 6, 6, 6,
                7.5, 7.5, 7.5, 7.5, 6, 6, 6,
            ])
            self.num_actions = 15
            self.num_dofs = 29
            self.default_dof_pos = np.array([
                -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
                -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
                0.0, 0.0, 0.0,
                0.5, 0.0, 0.2, 0.3, 0.0, 0.0, 0.0,
                0.5, 0.0, -0.2, 0.3, 0.0, 0.0, 0.0,
            ])
            self.torque_limits = np.array([
                88, 139, 88, 139, 50, 50,
                88, 139, 88, 139, 50, 50,
                88, 50, 50,
                25, 25, 25, 25, 20, 20, 20,
                25, 25, 25, 25, 20, 20, 20,
            ])
            self.arm_dof_lower_range = np.array([-0.4]*4+[-2.0]*3+[-0.4]*4+[-2.0]*3)
            self.arm_dof_upper_range = -self.arm_dof_lower_range
            self.dof_names = ["left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
                              "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
                              "waist_yaw", "waist_roll", "waist_pitch",
                              "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
                              "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw"]

        else:
            raise ValueError(f"Robot type {robot_type} not supported!")
        
        self.obs_indices = np.arange(self.num_dofs)
        
        self.sim_duration = 100 * 20.0
        self.sim_dt = 0.002
        self.sim_decimation = 10
        self.control_dt = self.sim_dt * self.sim_decimation
        
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.model.opt.timestep = self.sim_dt
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_step(self.model, self.data)
        self.viewer = mujoco_viewer.MujocoViewer(self.model, self.data)
        self.viewer.commands = np.zeros(8, dtype=np.float32)
        self.viewer.cam.distance = 2.5 # 5.0
        self.viewer.cam.elevation = 0.0
        self.viewer._key_callback = types.MethodType(_key_callback, self.viewer)
        glfw.set_key_callback(self.viewer.window, self.viewer._key_callback)
        
        self.last_action = np.zeros(self.num_actions, dtype=np.float32)
        self.action_scale = 0.25
        self.arm_action = self.default_dof_pos[15:] # 14 dim 
        self.prev_arm_action = self.default_dof_pos[15:] # 14 dim
        self.arm_blend = 0.0
        self.toggle_arm = False

        self.scales_ang_vel = 0.25
        self.scales_dof_vel = 0.05
        
        self.nj = 29
        self.n_priv = 3
        self.n_proprio = 3 + 2 + 2 + 23 * 3 + 2 + 15 # no wrist joint (model input)
        self.history_len = 10
        self.extra_history_len = 25
        self._n_demo_dof = 8 # 4+4 no wrist joint
        
        self.dof_pos = np.zeros(self.nj, dtype=np.float32)
        self.dof_vel = np.zeros(self.nj, dtype=np.float32)
        self.quat = np.zeros(4, dtype=np.float32)
        self.ang_vel = np.zeros(3, dtype=np.float32)
        self.last_action = np.zeros(self.nj)

        self.demo_obs_template = np.zeros((8 + 3 + 3 + 3, ))
        self.demo_obs_template[:self._n_demo_dof] = self.default_dof_pos[np.r_[15:19, 22:26]]
        self.demo_obs_template[self._n_demo_dof+6:self._n_demo_dof+9] = 0.75

        self.target_yaw = 0.0 

        self._in_place_stand_flag = True
        self.gait_cycle = np.array([0.25, 0.25])
        self.gait_freq = 1.3

        self.proprio_history_buf = deque(maxlen=self.history_len)
        self.extra_history_buf = deque(maxlen=self.extra_history_len)
        for i in range(self.history_len):
            self.proprio_history_buf.append(np.zeros(self.n_proprio))
        for i in range(self.extra_history_len):
            self.extra_history_buf.append(np.zeros(self.n_proprio))
    
        self.policy_jit = policy_jit

        self.adapter = torch.jit.load("adapter_jit.pt", map_location=self.device)
        self.adapter.eval()
        for param in self.adapter.parameters():
            param.requires_grad = False
        
        norm_stats = torch.load("adapter_norm_stats.pt", weights_only=False)
        self.input_mean = torch.tensor(norm_stats['input_mean'], device=self.device, dtype=torch.float32)
        self.input_std = torch.tensor(norm_stats['input_std'], device=self.device, dtype=torch.float32)
        self.output_mean = torch.tensor(norm_stats['output_mean'], device=self.device, dtype=torch.float32)
        self.output_std = torch.tensor(norm_stats['output_std'], device=self.device, dtype=torch.float32)

        self.adapter_input = torch.zeros((1, 8 + 4), device=self.device, dtype=torch.float32)
        self.adapter_output = torch.zeros((1, 15), device=self.device, dtype=torch.float32)

        _pelvis_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        if _pelvis_bid >= 0:
            self.data.qpos[0:3] = self.data.xpos[_pelvis_bid]
            self.data.qpos[3:7] = self.data.xquat[_pelvis_bid]
            mujoco.mj_forward(self.model, self.data)

        # Cache pelvis body id for orientation
        self.body_pelvis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

        urdf_path = "../assets/g1/g1_body29_hand14_virtual.urdf"
        frame_names = {
            "left": "left_hand_palm_link",
            "right": "right_hand_palm_link",
            "head": "head_site",
        }
        controlled_joint_names = [
            # upper arms + wrists; waist joints excluded from IK control
            "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
            "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
            # wrists (6 DoF)
            "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
            "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
        ]
        self.ik = PinkIKSolver(urdf_path, frame_names, controlled_joint_names)

        # initialize parameters for torso
        self.torso_height = 0.75
        self.torso_roll = 0
        self.torso_pitch = 0
        self.torso_yaw = 0


        # 是否正在全身旋转（冻结torso）
        self.is_body_rotating = False

        # 冻结的torso状态（旋转时使用）
        self.frozen_torso_height = 0.75
        self.frozen_torso_roll = 0.0
        self.frozen_torso_pitch = 0.0
        self.frozen_torso_yaw = 0.0

        # PICO 速度和 yaw 阈值
        self.velocity_threshold = 0.4  # 速度需要大于此值才让机器人走
        self.fixed_velocity = 0.5      # 给机器人的固定速度

        # 当前的 target_yaw（度数），用于判断是否需要更新
        self.current_target_yaw_deg = None  # 初始化为 None，按 T 后第一帧设为当前 foot_yaw
        self.teleop_initialized = False  # 标记是否已初始化 teleop

        # PICO 状态缓存（用于 stand_flag 判断）
        self.pico_is_walking = False  # 是否在走路
        self.prev_is_walking = False  # 上一帧是否在走路（用于检测行走结束）
        self.initial_foot_yaw = 0.0  # 初始 foot_yaw（用于计算相对值）
        self.current_dyaw_rad = 0.0  # 机器人当前yaw和目标yaw的差值（弧度）
        self.is_rotating = False  # 机器人是否正在转动（dyaw > 1度）
        self.prev_is_rotating = False  # 上一帧是否在转动（用于检测机器人停止）

        # 保存上一帧IK的解，用作下一次IK的初值（避免解的跳变）
        self.prev_ik_q = None

        # Torso RPY offset：第一帧IK解出的roll/pitch/yaw，后续所有RPY都减去这些offset
        self.torso_roll_offset = 0.0
        self.torso_pitch_offset = 0.0
        self.torso_yaw_offset = 0.0
        self.need_set_rpy_offset = False  # 标记是否需要在下次IK后设置offset

    def extract_data(self):
        self.dof_pos = self.data.qpos.astype(np.float32)[-self.num_dofs:]
        self.dof_vel = self.data.qvel.astype(np.float32)[-self.num_dofs:]
        self.quat = self.data.sensor('orientation').data.astype(np.float32)
        self.ang_vel = self.data.sensor('angular-velocity').data.astype(np.float32)
        
        
    def get_observation(self):
        rpy = quatToEuler(self.quat)

        self.target_yaw = self.viewer.commands[1]
        dyaw = rpy[2] - self.target_yaw

        # 更好的角度归一化方法
        dyaw = (dyaw + np.pi) % (2 * np.pi) - np.pi

        # 存储 dyaw 用于 standing_flag 判断
        self.current_dyaw_rad = dyaw

        if self._in_place_stand_flag:
            dyaw = 0.0

        obs_idx = np.r_[0:19, 22:26] 

        obs_dof_vel = self.dof_vel[obs_idx]
        obs_dof_vel[[4, 5, 10, 11, 13, 14]] = 0.0

        obs_dof_pos = self.dof_pos[obs_idx]
        obs_default_dof_pos = self.default_dof_pos[obs_idx]

        obs_last_action = self.last_action[obs_idx]

        gait_obs = np.sin(self.gait_cycle * 2 * np.pi)

        self.adapter_input = np.concatenate([np.zeros(4), obs_dof_pos[15:]])

        # self.adapter_input[0] = 0.75 + self.viewer.commands[3]
        # self.adapter_input[1] = self.viewer.commands[4]
        # self.adapter_input[2] = self.viewer.commands[5]
        # self.adapter_input[3] = self.viewer.commands[6]

        self.adapter_input[0] = self.torso_height
        self.adapter_input[1] = self.torso_yaw
        self.adapter_input[2] = self.torso_pitch
        self.adapter_input[3] = self.torso_roll

        self.adapter_input = torch.tensor(self.adapter_input).to(self.device, dtype=torch.float32).unsqueeze(0)
            
        self.adapter_input = (self.adapter_input - self.input_mean) / (self.input_std + 1e-8)
        self.adapter_output = self.adapter(self.adapter_input.view(1, -1))
        self.adapter_output = self.adapter_output * self.output_std + self.output_mean

        obs_prop = np.concatenate([
                    self.ang_vel * self.scales_ang_vel,
                    rpy[:2],
                    (np.sin(dyaw),
                    np.cos(dyaw)),
                    (obs_dof_pos - obs_default_dof_pos),
                    obs_dof_vel * self.scales_dof_vel,
                    obs_last_action,
                    gait_obs,
                    self.adapter_output.cpu().numpy().squeeze(),
        ])

        obs_priv = np.zeros((self.n_priv, ))
        obs_hist = np.array(self.proprio_history_buf).flatten()

        obs_demo = self.demo_obs_template.copy()
        obs_demo[:self._n_demo_dof] = obs_dof_pos[15:]
        obs_demo[self._n_demo_dof] = self.viewer.commands[0]
        obs_demo[self._n_demo_dof+1] = self.viewer.commands[2]
        # 基于 dyaw 判断机器人是否需要转动（状态机避免抖动）
        dyaw_deg = np.rad2deg(abs(self.current_dyaw_rad))

        # 状态机：开始转动阈值20°（去噪），停止转动阈值1°（转到位）
        start_rotation_threshold = 20.0  # 开始转动的阈值
        stop_rotation_threshold = 1.0    # 停止转动的阈值（机器人转到和人一样才停）

        # 保存上一帧状态，用于检测机器人停止转动的时刻
        self.prev_is_rotating = self.is_rotating

        if not self.is_rotating:
            # 当前不在转动，检查是否需要开始转动
            if dyaw_deg > start_rotation_threshold:
                self.is_rotating = True
        else:
            # 当前正在转动，检查是否可以停止（机器人转到位了）
            if dyaw_deg < stop_rotation_threshold:
                self.is_rotating = False

        # standing_flag = 不在走路 且 不在转动（机器人转到位了）
        self._in_place_stand_flag = (not self.pico_is_walking) and (not self.is_rotating)
        obs_demo[self._n_demo_dof+3] = self.torso_yaw
        obs_demo[self._n_demo_dof+4] = self.torso_pitch
        obs_demo[self._n_demo_dof+5] = self.torso_roll
        obs_demo[self._n_demo_dof+6:self._n_demo_dof+9] = self.torso_height

        self.proprio_history_buf.append(obs_prop)
        self.extra_history_buf.append(obs_prop)
        
        return np.concatenate((obs_prop, obs_demo, obs_priv, obs_hist))
    
    def get_q_pin_init(self):
        qpos_backup = self.data.qpos.copy()
        name_to_pos = {}
        joint_count = 0
        base_xyz=self.data.xpos[self.body_pelvis_id]
        base_quat_wxyz=self.data.xquat[self.body_pelvis_id]

        for j in range(self.model.njnt):
            jn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
            if jn is None:
                continue
            qadr = int(self.model.jnt_qposadr[j])
            jtype = int(self.model.jnt_type[j])
            if jtype == mujoco.mjtJoint.mjJNT_FREE:
                # MuJoCo: [x,y,z, qw,qx,qy,qz] -> Pinocchio: [x,y,z, qx,qy,qz,qw]
                q7 = qpos_backup[qadr:qadr+7].copy()
                x, y, z = float(q7[0]), float(q7[1]), float(q7[2])
                qw, qx, qy, qz = float(q7[3]), float(q7[4]), float(q7[5]), float(q7[6])
                name_to_pos[jn] = np.array([x, y, z, qx, qy, qz, qw], dtype=np.float64)
            else:
                name_to_pos[jn] = float(qpos_backup[qadr])
            joint_count += 1


        self.q_pin_init = self.ik.assemble_q(
            name_to_pos,
            base_xyz=self.data.xpos[self.body_pelvis_id],
            base_quat_wxyz=self.data.xquat[self.body_pelvis_id]
        )

        

        
    def run(self):        
        for i in range(int(self.sim_duration / self.sim_dt)):
            self.extract_data()
            
            if i % self.sim_decimation == 0:
                obs = self.get_observation()
                obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    extra_hist = torch.tensor(np.array(self.extra_history_buf).flatten().copy(), dtype=torch.float).view(1, -1).to(self.device)
                    raw_action = self.policy_jit(obs_tensor, extra_hist).cpu().numpy().squeeze()
                
                raw_action = np.clip(raw_action, -40., 40.)
                self.last_action = np.concatenate([raw_action.copy(), (self.dof_pos - self.default_dof_pos)[15:] / self.action_scale])
                scaled_actions = raw_action * self.action_scale

                if i % 100 == 0 and i > 0 and self.viewer.commands[7]:
                    # ===== 测量完整 teleop loop 延迟 =====
                    teleop_loop_start = time.time()

                    self.arm_blend = 0
                    self.prev_arm_action = self.dof_pos[15:].copy()

                    # ===== 测量 PICO 接收数据延迟 =====
                    pico_start = time.time()
                    head_rmat, left_pose, right_pose, left_qpos, right_qpos, waist_vx, waist_vz, foot_yaw = (
                        self.teleoperator.step(full_head=True)
                    )
                    pico_latency = (time.time() - pico_start) * 1000
                    print(f"[TIMING] PICO data receive: {pico_latency:.2f}ms")

                    # ===== 处理 PICO 速度和 yaw 数据 =====
                    # 第一次按 T 时，初始化参考值
                    if not self.teleop_initialized:
                        self.initial_foot_yaw = foot_yaw  # 保存初始绝对值
                        self.current_target_yaw_deg = 0.0  # 相对值初始化为 0
                        # 初始化 torso RPY 为当前状态
                        self.torso_height = 0.75
                        self.torso_roll = 0.0
                        self.torso_pitch = 0.0
                        self.torso_yaw = 0.0
                        # 更新冻结值
                        self.frozen_torso_height = 0.75
                        self.frozen_torso_roll = 0.0
                        self.frozen_torso_pitch = 0.0
                        self.frozen_torso_yaw = 0.0
                        # 重置IK初值（下一帧将使用当前机器人状态）
                        self.prev_ik_q = None
                        # 标记需要在第一次IK后设置RPY offset
                        self.need_set_rpy_offset = True
                        self.teleop_initialized = True
                        # print(f"\n[Teleop Initialized] Initial foot_yaw: {foot_yaw:.2f}°, torso reset")

                    # 处理前后速度 (vz 控制前后)
                    if abs(waist_vz) > self.velocity_threshold:
                        cmd_vx = -self.fixed_velocity if waist_vz > 0 else self.fixed_velocity  # 反向
                    else:
                        cmd_vx = 0.0

                    # 处理左右速度 (vx 控制左右)
                    if abs(waist_vx) > self.velocity_threshold:
                        cmd_vy = self.fixed_velocity if waist_vx > 0 else -self.fixed_velocity
                    else:
                        cmd_vy = 0.0

                    # 判断是否在走路（速度是否超过阈值）
                    is_walking = (abs(waist_vx) > self.velocity_threshold) or (abs(waist_vz) > self.velocity_threshold)

                    # 检测行走结束（从走路变为不走路）
                    walking_just_stopped = self.prev_is_walking and (not is_walking)
                    if walking_just_stopped:
                        # 行走结束：reset initial_foot_yaw，消除行走时脚部扰动的影响
                        self.initial_foot_yaw = foot_yaw
                        # print(f"\n[Walking Stopped] Reset initial_foot_yaw to {foot_yaw:.2f}°")

                    # 计算相对 yaw（相对于初始位置，不归一化以支持360度旋转）
                    relative_foot_yaw = foot_yaw - self.initial_foot_yaw

                    # 只有在不走路时才更新 target_yaw（走路时保持target_yaw不变，避免脚的扰动）
                    if not is_walking:
                        self.current_target_yaw_deg = -relative_foot_yaw  # 取反以匹配机器人坐标系

                    # 更新上一帧行走状态
                    self.prev_is_walking = is_walking
                    # 缓存状态用于 stand_flag 判断
                    self.pico_is_walking = is_walking

                    # 将当前 target_yaw 转换为弧度作为命令
                    cmd_yaw = np.deg2rad(self.current_target_yaw_deg)

                    # 更新 viewer.commands（覆盖键盘输入）
                    self.viewer.commands[0] = cmd_vx  # 前后
                    self.viewer.commands[2] = cmd_vy  # 左右
                    self.viewer.commands[1] = cmd_yaw  # yaw

                    # 使用VR目标位置
                    targets = {
                        "head":  (head_rmat[:3, 3], head_rmat[:3, :3]),
                        "left":  (left_pose[:3, 3],  left_pose[:3, :3]),
                        "right": (right_pose[:3, 3], right_pose[:3, :3]),
                    }

                    # ===== 检测是否需要开始旋转（基于relative_foot_yaw的绝对值）=====
                    # 逻辑：
                    # 1. 当abs(relative_foot_yaw) > 20度时，开始旋转并冻结torso
                    # 2. 机器人转动过程中，torso保持冻结
                    # 3. 当机器人转到位（is_rotating变False，dyaw < 1度）时，解冻torso并reset initial_foot_yaw

                    # 检测是否应该开始旋转（人转了>20度）
                    should_start_rotating = abs(relative_foot_yaw) > 20.0 and not self.is_body_rotating

                    if should_start_rotating:
                        # 刚开始旋转：冻结当前torso状态
                        self.is_body_rotating = True
                        self.frozen_torso_height = self.torso_height
                        self.frozen_torso_roll = self.torso_roll
                        self.frozen_torso_pitch = self.torso_pitch
                        self.frozen_torso_yaw = self.torso_yaw
                        # print(f"\n[Rotation Started] relative_foot_yaw={relative_foot_yaw:.1f}°, freezing torso_yaw={np.rad2deg(self.frozen_torso_yaw):.1f}°")

                    # ===== IK求解：使用上一帧的解作为初值，保证连续性 =====
                    if self.prev_ik_q is None:
                        # 第一帧：使用当前机器人状态作为初值
                        self.get_q_pin_init()
                        q_start = self.q_pin_init
                        ik_init_source = "robot_state"
                    else:
                        # 后续帧：使用上一帧IK的解作为初值
                        q_start = self.prev_ik_q
                        ik_init_source = "prev_ik"

                    h0_cmd = self.torso_height
                    rpy0_cmd = np.array([
                        self.torso_roll,
                        self.torso_pitch,
                        self.torso_yaw
                    ])

                    qpos_new, h_new, rpy_new = self.ik.solve(
                        q_start,
                        targets,
                        substeps=8,
                        h0=h0_cmd,
                        rpy0=rpy0_cmd,
                    )

                    # 保存本帧IK的解，供下一帧使用
                    self.prev_ik_q = qpos_new.copy()

                    # ===== 后处理：计算torso相对于身体的yaw =====
                    # IK解出的torso RPY（世界坐标系）
                    ik_roll_rad = rpy_new[0]
                    ik_pitch_rad = rpy_new[1]
                    ik_yaw_rad = rpy_new[2]

                    # 第一帧：保存IK解出的RPY作为offset
                    if self.need_set_rpy_offset:
                        self.torso_roll_offset = ik_roll_rad
                        self.torso_pitch_offset = ik_pitch_rad
                        self.torso_yaw_offset = ik_yaw_rad
                        self.need_set_rpy_offset = False
                        # print(f"\n[First Frame] Setting torso_rpy_offset = R:{np.rad2deg(self.torso_roll_offset):.2f}° P:{np.rad2deg(self.torso_pitch_offset):.2f}° Y:{np.rad2deg(self.torso_yaw_offset):.2f}°")

                    # 所有帧（包括第一帧）：减去offset，让第一帧的RPY都为0
                    ik_roll_relative = ik_roll_rad - self.torso_roll_offset
                    ik_pitch_relative = ik_pitch_rad - self.torso_pitch_offset
                    ik_yaw_relative = ik_yaw_rad - self.torso_yaw_offset

                    # 将人转动的角度（relative_foot_yaw）转换为弧度
                    foot_yaw_delta_rad = np.deg2rad(relative_foot_yaw)

                    # 计算torso相对于身体的yaw：(IK解 - offset) + 人转动的角度
                    torso_yaw_corrected_rad = ik_yaw_relative + foot_yaw_delta_rad

                    # 归一化到[-π, π]
                    torso_yaw_corrected = (torso_yaw_corrected_rad + np.pi) % (2 * np.pi) - np.pi

                    # # ===== 详细Debug输出 =====
                    # # 计算dyaw用于显示
                    # rpy_temp = quatToEuler(self.quat)
                    # dyaw_temp = np.rad2deg(abs(rpy_temp[2] - np.deg2rad(self.current_target_yaw_deg)))
                    # if dyaw_temp > 180:
                    #     dyaw_temp = 360 - dyaw_temp

                    # print(f"\n{'='*80}")
                    # print(f"[ANGLE DEBUG] IK初值来源: {ik_init_source}")
                    # print(f"  foot_yaw={foot_yaw:.2f}° initial={self.initial_foot_yaw:.2f}° relative={relative_foot_yaw:.2f}°")
                    # print(f"  机器人状态: dyaw={dyaw_temp:.2f}° prev_rotating={self.prev_is_rotating} is_rotating={self.is_rotating}")
                    # print(f"  IK解出的yaw: {np.rad2deg(ik_yaw_rad):.2f}° ({ik_yaw_rad:.3f}rad)")
                    # print(f"  torso_yaw计算: ik({ik_yaw_rad:.3f}) + delta({foot_yaw_delta_rad:.3f}) = {torso_yaw_corrected_rad:.3f}rad ({np.rad2deg(torso_yaw_corrected_rad):.2f}°)")
                    # print(f"  torso_yaw归一化后: {torso_yaw_corrected:.3f}rad ({np.rad2deg(torso_yaw_corrected):.2f}°)")
                    # print(f"{'='*80}")

                    # 旋转处理
                    if self.is_body_rotating:
                        # 旋转中：使用冻结的torso_yaw，保持上半身相对下半身姿态不变
                        torso_yaw_final = self.frozen_torso_yaw
                        rotation_tag = "[ROTATING]"
                    else:
                        # 非旋转：使用校正后的yaw
                        torso_yaw_final = torso_yaw_corrected
                        rotation_tag = "[NORMAL]"

                    # 检测机器人是否转到位了（dyaw < 1度）
                    # is_rotating状态在get_observation()中已经更新
                    # 如果机器人转到位，解冻torso并reset initial_foot_yaw
                    if self.is_body_rotating and (not self.is_rotating):
                        # 机器人已经转到位（dyaw < 1度），解冻torso
                        self.is_body_rotating = False
                        # Reset initial_foot_yaw，让下一帧torso_yaw_corrected = frozen_torso_yaw（避免跳变）
                        frozen_yaw_normalized = (self.frozen_torso_yaw + np.pi) % (2 * np.pi) - np.pi
                        self.initial_foot_yaw = foot_yaw + np.rad2deg(ik_yaw_rad) - np.rad2deg(frozen_yaw_normalized)
                        # print(f"\n[Robot Reached Target] dyaw < 1°, unfreezing torso, adjusted initial_foot_yaw to {self.initial_foot_yaw:.1f}°")

                    # # 状态输出
                    # print(f"  {rotation_tag} final_torso_yaw={np.rad2deg(torso_yaw_final):.2f}° frozen={np.rad2deg(self.frozen_torso_yaw):.2f}°")

                    # 更新torso状态为最终结果（使用减去offset后的相对值）
                    self.torso_height = h_new
                    self.torso_roll = ik_roll_relative  # 使用减去offset后的值
                    self.torso_pitch = ik_pitch_relative  # 使用减去offset后的值
                    self.torso_yaw = torso_yaw_final  # 旋转中用冻结值，非旋转用校正值（已经是相对值）

                    # 使用原始arm IK求解手臂关节角
                    current_lr_arm_q = self.dof_pos[15:]
                    sol_q, tau_ff = self.arm_ik.solve_ik(
                        left_pose, right_pose, current_lr_arm_q, None
                    )

                    self.arm_action = sol_q
                    self.toggle_arm = True

                    current_q = self.dof_pos[15:]
                    delta_q = self.arm_action - current_q
                    velocity_limit = 30.0 
                    max_step = velocity_limit * self.control_dt  # 每次控制周期最大可移动角度

                    motion_scale = np.max(np.abs(delta_q)) / max_step
                    if motion_scale > 1.0:
                        self.arm_action = current_q + delta_q / motion_scale

                    # ===== 测量完整 teleop loop 延迟（结束）=====
                    teleop_loop_latency = (time.time() - teleop_loop_start) * 1000
                    print(f"[TIMING] Full teleop loop: {teleop_loop_latency:.2f}ms\n")

                elif not self.viewer.commands[7]:
                    if self.toggle_arm:
                        self.toggle_arm = False
                        self.arm_blend = 0
                        self.prev_arm_action = self.dof_pos[15:].copy()
                        self.arm_action = self.default_dof_pos[15:]
                        # 重置 teleop 初始化标志和yaw offset，下次按 T 时重新初始化
                        self.teleop_initialized = False
                        self.torso_roll_offset = 0.0
                        self.torso_pitch_offset = 0.0
                        self.torso_yaw_offset = 0.0
                        self.need_set_rpy_offset = False
                        # print("\n[Teleop Disabled] Resetting teleop_initialized flag and torso_rpy_offset")
                pd_target = np.concatenate([scaled_actions, np.zeros(14)]) + self.default_dof_pos


                pd_tauff = self.body_ik.compute_whole_body_tau(pd_target)

                pd_target[15:] = (1 - self.arm_blend) * self.prev_arm_action + self.arm_blend * self.arm_action
                self.arm_blend = min(1.0, self.arm_blend + 0.1)
                

                self.gait_cycle = np.remainder(self.gait_cycle + self.control_dt * self.gait_freq, 1.0)
                if self._in_place_stand_flag and ((np.abs(self.gait_cycle[0] - 0.25) < 0.05) or (np.abs(self.gait_cycle[1] - 0.25) < 0.05)):
                    self.gait_cycle = np.array([0.25, 0.25])
                if (not self._in_place_stand_flag) and ((np.abs(self.gait_cycle[0] - 0.25) < 0.05) and (np.abs(self.gait_cycle[1] - 0.25) < 0.05)):
                    self.gait_cycle = np.array([0.25, 0.75])
                
                # self.viewer.cam.azimuth += 0.1
                self.viewer.cam.lookat = self.data.qpos.astype(np.float32)[:3]
                self.viewer.render()
                
            torque = (pd_target - self.dof_pos) * self.stiffness - self.dof_vel * self.damping
            torque = np.clip(torque, -self.torque_limits, self.torque_limits)
            
            self.data.ctrl = torque
            
            mujoco.mj_step(self.model, self.data)

        self.viewer.close()
        # Note: PICO SDK cleanup is handled in the finally block

if __name__ == "__main__":

    robot = "g1"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # device = "cpu"

    policy_pth = 'amo_jit.pt'

    policy_jit = torch.jit.load(policy_pth, map_location=device)

    env = HumanoidEnv(policy_jit=policy_jit, robot_type=robot, device=device)

    try:
        env.run()
    except KeyboardInterrupt:
        print("\n[Ctrl+C] Shutting down gracefully...")
    finally:
        # 确保 PICO SDK 被正确关闭
        if hasattr(env, 'teleoperator'):
            env.teleoperator.shutdown()
            print("[CLEANUP] PICO SDK closed successfully")
        
        
