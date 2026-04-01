import os
import sys
import threading
import time
import traceback
from collections import deque
from multiprocessing import (Array, Event, Lock, Manager, Process, Queue,
                             shared_memory)

import mujoco
import numpy as np
import torch
from lidar import LidarProcess
from merger import DataMerger
from robot_control.robot_body import G1_29_BodyController
from robot_control.robot_body_ik import G1_29_BodyIK
from robot_control.robot_hand_inspire import Inspire_Controller
from robot_control.robot_hand_unitree import Dex3_1_Controller
from utils.logger import logger
from writers import IKDataWriter
from robot_control.compute_tau import GetTauer

from vr_pico import VuerTeleop

from scipy.spatial.transform import Rotation

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from constants import *

CONTROL_DELAY = 1.0 / 60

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


class RobotTaskmaster:
    def __init__(
        self, task_name, shared_data, robot_shm_array, teleop_shm_array, robot="h1"
    ): 
        
        self.get_tauer = GetTauer()

        self.task_name = task_name
        self.robot = robot

        self.shared_data = shared_data
        self.episode_kill_event = shared_data["kill_event"]
        self.session_start_event = shared_data["session_start_event"]
        self.failure_event = shared_data["failure_event"]  # TODO: redundent
        self.end_event = shared_data["end_event"]  # TODO: redundent

        self.robot_shm_array = robot_shm_array
        self.teleop_shm_array = teleop_shm_array

        self.teleop_lock = Lock()

        # Controller parameters
        self.vx = 0.0
        self.vy = 0.0

        # AMO parameters
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.scales_ang_vel = 0.25
        self.scales_dof_vel = 0.05

        self.nj = 29
        self.n_priv = 3
        self.n_proprio = 3 + 2 + 2 + 23 * 3 + 2 + 15 # no wrist joint (model input)
        self.history_len = 10
        self.extra_history_len = 25
        self._n_demo_dof = 8 # 4+4 no wrist joint

        self.default_dof_pos = np.array([
                -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
                -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
                0.0, 0.0, 0.0,
                0.5, 0.0, 0.2, 0.3, 0.0, 0.0, 0.0,
                0.5, 0.0, -0.2, 0.3, 0.0, 0.0, 0.0,
            ])
        
        self.motorstate = np.zeros(self.nj, dtype=np.float32)
        self.velstate = np.zeros(self.nj, dtype=np.float32)
        self.quat = np.zeros(4, dtype=np.float32)
        self.ang_vel = np.zeros(3, dtype=np.float32)
        self.last_action = np.zeros(self.nj)
        self.action_scale = 0.25
        
        self.demo_obs_template = np.zeros((8 + 3 + 3 + 3, ))
        self.demo_obs_template[:self._n_demo_dof] = self.default_dof_pos[np.r_[15:19, 22:26]]
        self.demo_obs_template[self._n_demo_dof+6:self._n_demo_dof+9] = 0.75
        
        self.target_yaw = 0.0 
        self.reset_yaw_offset = True
        self.yaw_offset = 0.0
        self.dyaw = 0.0

        self.dt = 0.02

        self._in_place_stand_flag = True
        self.gait_cycle = np.array([0.25, 0.25])
        self.gait_freq = 1.3
        self.control_dt = 0.02

        # self.gait_cycle = np.remainder(self.gait_cycle + self.control_dt * self.gait_freq, 1.0)
        # if self._in_place_stand_flag and ((np.abs(self.gait_cycle[0] - 0.25) < 0.05) or (np.abs(self.gait_cycle[1] - 0.25) < 0.05)):
        #     self.gait_cycle = np.array([0.25, 0.25])
        # if (not self._in_place_stand_flag) and ((np.abs(self.gait_cycle[0] - 0.25) < 0.05) and (np.abs(self.gait_cycle[1] - 0.25) < 0.05)):
        #     self.gait_cycle = np.array([0.25, 0.75])

        self.proprio_history_buf = deque(maxlen=self.history_len)
        self.extra_history_buf = deque(maxlen=self.extra_history_len)
        for i in range(self.history_len):
            self.proprio_history_buf.append(np.zeros(self.n_proprio))
        for i in range(self.extra_history_len):
            self.extra_history_buf.append(np.zeros(self.n_proprio))
        
        self.adapter = torch.jit.load("adapter_jit.pt", map_location=self.device)
        self.adapter.eval()
        for param in self.adapter.parameters():
            param.requires_grad = False
        
        norm_stats = torch.load("adapter_norm_stats.pt", weights_only=False)
        self.input_mean = torch.tensor(norm_stats['input_mean'], device=self.device, dtype=torch.float32)
        self.input_std = torch.tensor(norm_stats['input_std'], device=self.device, dtype=torch.float32)
        self.output_mean = torch.tensor(norm_stats['output_mean'], device=self.device, dtype=torch.float32)
        self.output_std = torch.tensor(norm_stats['output_std'], device=self.device, dtype=torch.float32)

        # self.adapter_input = torch.zeros((1, 8 + 4), device=self.device, dtype=torch.float32)
        self.adapter_output = torch.zeros((1, 15), device=self.device, dtype=torch.float32)

        # initialize parameters for torso
        self.torso_height = 0.75
        self.torso_roll = 0.0
        self.torso_pitch = 0.0
        self.torso_yaw = 0.0

        self.prev_torso_roll   = 0.0
        self.prev_torso_pitch  = 0.0
        self.prev_torso_yaw    = 0.0
        self.prev_torso_height = 0.75
        self.prev_arm = None
        self.prev_hand = None

        self.prev_vx = 0.0
        self.prev_vy = 0.0
        self.prev_dyaw = 0.0
        self.prev_target_yaw = 0.0

        self.teleoperator = VuerTeleop()

        # PICO 速度和 yaw 阈值
        self.velocity_threshold = 0.4  # 速度需要大于此值才让机器人走
        self.fixed_velocity = 0.5      # 给机器人的固定速度

        # PICO 状态缓存
        self.pico_is_walking = False
        self.prev_is_walking = False
        self.initial_foot_yaw = 0.0
        self.current_target_yaw_deg = 0.0  # Initialize to 0.0 instead of None for maintain_standing
        self.teleop_initialized = False

        # 旋转状态机
        self.current_dyaw_rad = 0.0
        self.is_rotating = False
        self.prev_is_rotating = False

        # 全身旋转标志（冻结torso）
        self.is_body_rotating = False
        self.frozen_torso_height = 0.75
        self.frozen_torso_roll = 0.0
        self.frozen_torso_pitch = 0.0
        self.frozen_torso_yaw = 0.0

        # IK warm start：保存上一帧IK的解，用作下一次IK的初值（避免解的跳变）
        self.prev_ik_q = None

        # Torso RPY offset：第一帧IK解出的roll/pitch/yaw，后续所有RPY都减去这些offset
        self.torso_roll_offset = 0.0
        self.torso_pitch_offset = 0.0
        self.torso_yaw_offset = 0.0
        self.need_set_rpy_offset = False  # 标记是否需要在下次IK后设置offset

        try:
            if robot == "g1":
                logger.info("Using g1 controllers")
                self.body_ctrl = G1_29_BodyController()
                print("body_ctrl ok!")
                self.body_ik = G1_29_BodyIK(Visualization=False)
                print("body_ik ok!")
                self.dual_hand_data_lock = Lock()
                dual_hand_state_array = Array(
                    "d", 14, lock=False
                )  # [output] current left, right hand state(14) data.
                dual_hand_action_array = Array(
                    "d", 14, lock=False
                )  # [output] current left, right hand action(14) data.
                self.hand_shm = shared_memory.SharedMemory(
                    create=True, size=14 * np.dtype(np.float64).itemsize
                )
                self.hand_shm_array = np.ndarray(
                    (14,), dtype=np.float64, buffer=self.hand_shm.buf
                )

                self.hand_ctrl = Dex3_1_Controller(
                    self.hand_shm_array,
                    self.dual_hand_data_lock,
                    dual_hand_state_array,
                    dual_hand_action_array,
                )
            else:
                logger.error("unknown robot")
                exit(-1)
        except Exception as e:
            logger.error(f"Master: failed initalizing controllers/ik_solvers: {e}")
            traceback.print_exc()
            logger.error(f"Master: exiting")
            exit(-1)

        self.first = True
        self.lidar_proc = None
        self.merge_proc = None
        self.ik_writer = None
        self.running = False
        # self.h1_lock = Lock()

    
    

    def safelySetMotor(self, sol_q, last_sol_q, tau_ff):
        arm_q_poseList = sol_q[15:]
        arm_q_tau_ff = tau_ff[15:]
        lower_q_poseList = sol_q[:15]
        lower_q_tau_ff = tau_ff[:15]
        dynamic_thresholds = np.array(
            [np.pi / 2] * 15 # lower body
            + [np.pi / 3] * 5  # left shoulder and elbow
            + [np.pi] * 2  # left wrists
            + [np.pi / 3] * 5
            + [np.pi] * 2
        )
        if last_sol_q is None:
            self.body_ctrl.ctrl_whole_body(arm_q_poseList, arm_q_tau_ff, lower_q_poseList, lower_q_tau_ff, True)
            return True

        if last_sol_q is not None and np.any(
            np.abs(last_sol_q - sol_q) > dynamic_thresholds
        ):
            logger.error("Master: ik movement too large!")
            return False

        logger.debug("Master: preparing to set motor")
        self.body_ctrl.ctrl_whole_body(arm_q_poseList, arm_q_tau_ff, lower_q_poseList, lower_q_tau_ff)
        logger.debug("Master: motor set")
        return True

    def setHandMotors(self, right_qpos, left_qpos):
        if right_qpos is not None and left_qpos is not None:
            right_hand_angles = [1.7 - right_qpos[i] for i in [4, 6, 2, 0]]
            right_hand_angles.append(1.2 - right_qpos[8])
            right_hand_angles.append(0.5 - right_qpos[9])

            left_hand_angles = [1.7 - left_qpos[i] for i in [4, 6, 2, 0]]
            left_hand_angles.append(1.2 - left_qpos[8])
            left_hand_angles.append(0.5 - left_qpos[9])
            self.hand_ctrl.ctrl_dual_hand(right_hand_angles, left_hand_angles)
            # self.left_hand_array[:] = left_qpos
            # self.right_hand_array[:] = right_qpos
            # self.hand_ctrl.ctrl_dual_hand(right_qpos, left_qpos)
        return left_qpos, right_qpos

    def start(self):
        # logger.debug(f"Master: Process ID (PID) {os.getpid()}")
        try:
            stabilize_thread = threading.Thread(target=self.maintain_standing, daemon=True)
            self.reset_yaw_offset = True 
            stabilize_thread.start()
            while not self.end_event.is_set():
                logger.info("Master: waiting to start")
                self.session_start_event.wait() # print s to teleop
                logger.info(
                    "Master: start event recvd. clearing start event. starting session"
                )
                self.reset_yaw_offset = True
                self.run_session()
                logger.debug("Master: merging data...")
                if not self.failure_event.is_set():
                    self.merge_data()  # TODO: maybe a separate thread?
                    logger.info("Master: merge finished. Preparing for a new run...")
                else:
                    # self.delete_last_data()
                    logger.info(
                        "Master: not merging. Preparing for a new run to override..."
                    )
                self.reset()
                logger.info("Master: reset finished")
        finally:
            self.stop()

            if self.robot == "g1":
                self.hand_shm.close()
                self.hand_shm.unlink()
            logger.info("Master: exited")



    def process_pico_locomotion(self, waist_vx, waist_vz, foot_yaw):
        """
        处理PICO的速度和yaw数据,返回机器人的运动命令

        Args:
            waist_vx: PICO腰部左右速度
            waist_vz: PICO腰部前后速度
            foot_yaw: PICO脚的yaw角度(degree)

        Returns:
            cmd_vx: 机器人前后速度命令
            cmd_vy: 机器人左右速度命令
            cmd_yaw: 机器人yaw角度命令(rad)
        """
        # 第一次初始化
        if not self.teleop_initialized:
            self.initial_foot_yaw = foot_yaw
            self.current_target_yaw_deg = 0.0
            self.torso_height = 0.75
            self.torso_roll = 0.0
            self.torso_pitch = 0.0
            self.torso_yaw = 0.0
            self.frozen_torso_height = 0.75
            self.frozen_torso_roll = 0.0
            self.frozen_torso_pitch = 0.0
            self.frozen_torso_yaw = 0.0
            # 重置IK初值（下一帧将使用当前机器人状态）
            self.prev_ik_q = None
            # 标记需要在第一次IK后设置RPY offset
            self.need_set_rpy_offset = True
            self.teleop_initialized = True
            logger.info(f"[Teleop Initialized] Initial foot_yaw: {foot_yaw:.2f}°, torso reset")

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

        # 判断是否在走路
        is_walking = (abs(waist_vx) > self.velocity_threshold) or (abs(waist_vz) > self.velocity_threshold)

        # 检测行走结束
        walking_just_stopped = self.prev_is_walking and (not is_walking)
        if walking_just_stopped:
            self.initial_foot_yaw = foot_yaw
            logger.info(f"[Walking Stopped] Reset initial_foot_yaw to {foot_yaw:.2f}°")

        # 计算相对 yaw
        relative_foot_yaw = foot_yaw - self.initial_foot_yaw

        # 只有在不走路时才更新 target_yaw
        if not is_walking:
            self.current_target_yaw_deg = -relative_foot_yaw

        # 更新状态
        self.prev_is_walking = is_walking
        self.pico_is_walking = is_walking

        # 转换为命令
        cmd_yaw = np.deg2rad(self.current_target_yaw_deg)

        # 检测是否应该开始旋转（人转了>20度）
        should_start_rotating = abs(relative_foot_yaw) > 20.0 and not self.is_body_rotating
        if should_start_rotating:
            self.is_body_rotating = True
            self.frozen_torso_height = self.torso_height
            self.frozen_torso_roll = self.torso_roll
            self.frozen_torso_pitch = self.torso_pitch
            self.frozen_torso_yaw = self.torso_yaw
            logger.info(f"[Rotation Started] relative_foot_yaw={relative_foot_yaw:.1f}°, freezing torso_yaw={np.rad2deg(self.frozen_torso_yaw):.1f}°")

        return cmd_vx, cmd_vy, cmd_yaw

    def update_rotation_state_machine(self, rpy):
        """
        更新机器人旋转状态机

        Args:
            rpy: 机器人当前的roll, pitch, yaw
        """
        # 计算dyaw
        # dyaw = rpy[2] - self.yaw_offset - np.deg2rad(self.current_target_yaw_deg)
        dyaw = rpy[2] - self.yaw_offset - self.target_yaw

        dyaw = np.remainder(dyaw + np.pi, 2 * np.pi) - np.pi
        self.current_dyaw_rad = dyaw

        dyaw_deg = np.rad2deg(abs(dyaw))

        # 状态机：开始转动阈值20°，停止转动阈值1°
        start_rotation_threshold = 20.0
        stop_rotation_threshold = 1.0

        # 保存上一帧状态
        self.prev_is_rotating = self.is_rotating

        if not self.is_rotating:
            if dyaw_deg > start_rotation_threshold:
                self.is_rotating = True
        else:
            if dyaw_deg < stop_rotation_threshold:
                self.is_rotating = False

    def process_torso_after_rotation(self, ik_yaw_rad, foot_yaw):
        """
        处理旋转后的torso状态, 检测机器人是否转到位并解冻

        Args:
            ik_yaw_rad: IK解出的torso yaw(rad)
            foot_yaw: 当前人的foot_yaw(degree)
        """
        # 检测机器人是否转到位了（dyaw < 1度）
        if self.is_body_rotating and (not self.is_rotating):
            # 机器人已经转到位，解冻torso
            self.is_body_rotating = False
            # Reset initial_foot_yaw，避免跳变
            frozen_yaw_normalized = (self.frozen_torso_yaw + np.pi) % (2 * np.pi) - np.pi
            self.initial_foot_yaw = foot_yaw + np.rad2deg(ik_yaw_rad) - np.rad2deg(frozen_yaw_normalized)
            logger.info(f"[Robot Reached Target] dyaw < 1°, unfreezing torso, adjusted initial_foot_yaw to {self.initial_foot_yaw:.1f}°")

    def get_ik_observation(self, record=True):
        rpy = self.rpy

        if record and self.teleop_initialized:
            # Teleop模式：只有在teleop初始化后才使用rotation state machine
            self.update_rotation_state_machine(rpy)
            dyaw = self.current_dyaw_rad
            if self._in_place_stand_flag:
                dyaw = 0.0
            self.dyaw = dyaw
        elif record and not self.teleop_initialized:
            # 站立模式（teleop未初始化）：不转向，dyaw=0
            self.dyaw = 0.0
        else:
            dyaw = rpy[2] - self.yaw_offset - self.target_yaw
            dyaw = np.remainder(dyaw + np.pi, 2 * np.pi) - np.pi
            if self._in_place_stand_flag:
                dyaw = 0.0

            self.dyaw = dyaw



        obs_idx = np.r_[0:19, 22:26] 
        obs_dof_vel = self.velstate[obs_idx]
        obs_dof_vel[[4, 5, 10, 11, 13, 14]] = 0.0

        obs_dof_pos = self.motorstate[obs_idx]
        obs_default_dof_pos = self.default_dof_pos[obs_idx]

        obs_last_action = self.last_action[obs_idx]

        gait_obs = np.sin(self.gait_cycle * 2 * np.pi)

        adapter_input_np = np.concatenate([np.zeros(4), obs_dof_pos[15:]])

        adapter_input_np[0] = self.torso_height
        adapter_input_np[1] = self.torso_yaw
        adapter_input_np[2] = self.torso_pitch
        adapter_input_np[3] = self.torso_roll

        self.adapter_input = torch.tensor(adapter_input_np).to(self.device, dtype=torch.float32).unsqueeze(0)

        self.adapter_input = (self.adapter_input - self.input_mean) / (self.input_std + 1e-8)
        self.adapter_output = self.adapter(self.adapter_input.view(1, -1))
        self.adapter_output = self.adapter_output * self.output_std + self.output_mean

        obs_prop = np.concatenate([
                    self.ang_vel * self.scales_ang_vel,
                    rpy[:2],
                    (np.sin(self.dyaw),
                    np.cos(self.dyaw)),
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
        obs_demo[self._n_demo_dof] = self.vx
        obs_demo[self._n_demo_dof+1] = self.vy
        # standing_flag = 不在走路 且 不在转动（机器人转到位了）
        self._in_place_stand_flag = (not self.pico_is_walking) and (not self.is_rotating)

        obs_demo[self._n_demo_dof+3] = self.torso_yaw
        obs_demo[self._n_demo_dof+4] = self.torso_pitch
        obs_demo[self._n_demo_dof+5] = self.torso_roll
        obs_demo[self._n_demo_dof+6:self._n_demo_dof+9] = self.torso_height

        self.proprio_history_buf.append(obs_prop)
        self.extra_history_buf.append(obs_prop)

        self.observation = np.concatenate((obs_prop, obs_demo, obs_priv, obs_hist))
        self.extra_hist = self.extra_history_buf

        self.gait_cycle = np.remainder(self.gait_cycle + self.control_dt * self.gait_freq, 1.0)
        if self._in_place_stand_flag and ((np.abs(self.gait_cycle[0] - 0.25) < 0.05) or (np.abs(self.gait_cycle[1] - 0.25) < 0.05)):
            self.gait_cycle = np.array([0.25, 0.25])
        if (not self._in_place_stand_flag) and ((np.abs(self.gait_cycle[0] - 0.25) < 0.05) and (np.abs(self.gait_cycle[1] - 0.25) < 0.05)):
            self.gait_cycle = np.array([0.25, 0.75])

        return self.observation, self.extra_hist

        




    def get_robot_data(self):
        motorstate = self.body_ctrl.get_current_motor_q()
        self.motorstate = motorstate
        velstate = self.body_ctrl.get_current_motor_dq()
        self.velstate = velstate
        logger.debug(f"motorstate f{motorstate}")

        controllerstate = self.body_ctrl.remote_controller
        buttons = controllerstate.button

        # 只保留紧急停止功能
        if buttons[3]:  # KeyMap.A
            logger.warning("[E-STOP] Emergency stop button pressed! Triggering shutdown...")
            self.end_event.set()
            self.session_start_event.set()
            self.episode_kill_event.set()

        # vx, vy, vyaw 现在由 process_pico_locomotion 设置，不再从遥控器获取

        handstate = self.hand_ctrl.get_current_dual_hand_q()
        self.handstate = handstate
        if self.robot == "g1":
            hand_press_state = self.hand_ctrl.get_current_dual_hand_pressure()
            robot_sizes = G1_sizes

        imustate = self.body_ctrl.get_imu_data()
        self.imustate = imustate
        self.quat = np.array(imustate.quaternion, dtype=np.float32)
        self.imu_rpy = np.array(imustate.rpy, dtype=np.float32)
        self.rpy = quatToEuler(self.quat)

        imu_yaw = self.rpy[2]

        if self.reset_yaw_offset:
            self.yaw_offset = imu_yaw
            self.reset_yaw_offset = False 

        self.ang_vel = np.array(imustate.gyroscope, dtype=np.float32)

        odomstate = self.body_ctrl.get_odom_data()
        self.odomstate = odomstate
        self.odom_pos = odomstate["position"]
        self.odom_vel = odomstate["velocity"]

        # self.torso_height = self.odom_pos[2]
        # self.torso_roll = self.rpy[0]
        # self.torso_pitch = self.rpy[1]
        # self.torso_yaw = self.rpy[2]


        # var_imu = dir(imustate)
        current_lr_arm_q = self.body_ctrl.get_current_dual_arm_q()
        current_lr_arm_dq = self.body_ctrl.get_current_dual_arm_dq()

        motor_state_size = robot_sizes.ARM_STATE_SIZE + robot_sizes.LEG_STATE_SIZE
        # with self.h1_lock:
        motor_start = 0
        hand_start = motor_start + motor_state_size
        quat_start = hand_start + robot_sizes.HAND_STATE_SIZE
        accel_start = quat_start + robot_sizes.IMU_QUATERNION_SIZE
        gyro_start = accel_start + robot_sizes.IMU_ACCELEROMETER_SIZE
        rpy_start = gyro_start + robot_sizes.IMU_GYROSCOPE_SIZE
        pos_start = rpy_start + robot_sizes.IMU_RPY_SIZE
        velocity_start = pos_start + robot_sizes.ODOM_POSITION_SIZE
        odom_rpy_start = velocity_start + robot_sizes.ODOM_VELOCITY_SIZE
        odom_quat_start = odom_rpy_start + robot_sizes.ODOM_RPY_SIZE
        odom_quat_end = odom_quat_start + robot_sizes.ODOM_QUATERNION_SIZE

        self.robot_shm_array[motor_start:hand_start] = motorstate[0:motor_state_size]
        self.robot_shm_array[hand_start:quat_start] = handstate
        self.robot_shm_array[quat_start:accel_start] = imustate.quaternion
        self.robot_shm_array[accel_start:gyro_start] = imustate.accelerometer
        self.robot_shm_array[gyro_start:rpy_start] = imustate.gyroscope
        self.robot_shm_array[rpy_start:pos_start] = imustate.rpy

        # self.robot_shm_array[pos_start:velocity_start] = odomstate["position"]
        # self.robot_shm_array[velocity_start:odom_rpy_start] = odomstate["velocity"]
        # self.robot_shm_array[odom_rpy_start:odom_quat_start] = odomstate["orientation_rpy"]
        # self.robot_shm_array[odom_quat_start:odom_quat_end] = odomstate["orientation_quaternion"]

        if self.robot == "g1":
            # press_start = rpy_start + robot_sizes.IMU_RPY_SIZE
            # self.robot_shm_array[rpy_start:press_start] = imustate.rpy
            self.robot_shm_array[pos_start:velocity_start] = odomstate["position"]
            self.robot_shm_array[velocity_start:odom_rpy_start] = odomstate["velocity"]
            self.robot_shm_array[odom_rpy_start:odom_quat_start] = odomstate[
                "orientation_rpy"
            ]
            self.robot_shm_array[odom_quat_start:odom_quat_end] = odomstate[
                "orientation_quaternion"
            ]

            self.robot_shm_array[
                odom_quat_end : odom_quat_end + robot_sizes.HAND_PRESS_SIZE
            ] = hand_press_state.flatten()

        # elif self.robot == "h1":
        #     self.robot_shm_array[rpy_start:] = imustate.rpy

        return current_lr_arm_q, current_lr_arm_dq

    def get_teleoperator_data(self):
        with self.teleop_lock:
            teleop_data = self.teleop_shm_array.copy()
        # logger.debug(f"Master: receving data : {teleop_data}")
        if np.all(teleop_data == 0):
            logger.debug(f"Master: not receving data yet: {teleop_data}")
            return False, None, None, None, None, None
        head_rmat = teleop_data[0:16].reshape(4, 4)
        left_pose = teleop_data[16:32].reshape(4, 4)
        right_pose = teleop_data[32:48].reshape(4, 4)
        left_qpos = teleop_data[48:55]
        right_qpos = teleop_data[55:62]
        return True, head_rmat, left_pose, right_pose, left_qpos, right_qpos

    def _session_init(self):
        if "dirname" not in self.shared_data:
            logger.error("Master: failed to get dirname")
            exit(-1)
        self.lidar_proc = LidarProcess(self.shared_data["dirname"])
        self.lidar_proc.run()
        logger.debug("Master: lidar process started")
        self.running = True
        self.ik_writer = IKDataWriter(self.shared_data["dirname"])
        logger.debug("Master: getting teleop shm name")


    def maintain_standing(self):
        logger.info("Master: Entering pre-run stabilization loop (maintain_standing)...")
        last_pd_target = None
        self.episode_kill_event.set()
        while not self.end_event.is_set():
            # print("end_event set")
            self.episode_kill_event.wait()
            # print("get kill event")
            while self.episode_kill_event.is_set():
                try:
                    start_time = time.time()
                    # print("kill event get True")
                    current_lr_arm_q, current_lr_arm_dq = self.get_robot_data()
                    self.torso_height = 0.75
                    self.torso_roll = 0.0
                    self.torso_pitch = 0.0
                    self.torso_yaw = 0.0
                    # print("rpy:", self.torso_roll, self.torso_pitch, self.torso_yaw)
                    # print("height:", self.torso_height)
                    self.get_ik_observation()

                    # print("observation:", self.observation)
                    # print("extra_history:", self.extra_hist)

                    pd_target, pd_tauff, raw_action = self.body_ik.solve_whole_body_ik(
                        left_wrist=None,
                        right_wrist=None,
                        current_lr_arm_q=current_lr_arm_q,
                        current_lr_arm_dq=current_lr_arm_dq,
                        observation=self.observation,
                        extra_hist=self.extra_hist,
                        is_teleop=False
                    )

                    self.last_action = np.concatenate([raw_action.copy(), (self.motorstate - self.default_dof_pos)[15:] / self.action_scale])
                    

                    # print("pd_target:", pd_target)

                    # pd_tauff = np.zeros(29)

                    ok = self.safelySetMotor(pd_target, last_pd_target, pd_tauff)
                    if ok:
                        last_pd_target = pd_target
                    else:
                        continue

                    end_time = time.time()

                    # print("loop time:",end_time-start_time)

                except Exception as e:
                    logger.error(f"[maintain_standing] error: {e}")
                    traceback.print_exc()
                    time.sleep(0.05)
                    continue

                time.sleep(0.02)

        logger.info("Master: Standing stabilization loop exited.")




    def run_session(self):
        self._session_init()
        last_pd_target = None
        logger.debug("Master: waiting for kill event")

        # 重置PICO相关状态
        self.teleop_initialized = False
        self.torso_roll_offset = 0.0
        self.torso_pitch_offset = 0.0
        self.torso_yaw_offset = 0.0
        self.need_set_rpy_offset = False
        self.reset_yaw_offset = False
        self.vx = 0.0
        self.vy = 0.0
        self.target_yaw = 0.0
        self.dyaw = 0.0

        is_first_frame = True
        while not self.episode_kill_event.is_set():
            start_time = time.time()
            # logger.debug("Master: looping")
            if is_first_frame:
                self.reset_yaw_offset = True
                is_first_frame = False

            # ===== 1. 获取机器人数据 =====
            t1 = time.time()
            current_lr_arm_q, current_lr_arm_dq = self.get_robot_data()
            motor_time = time.time()
            # print(f"[TIMING] get_robot_data: {(motor_time - t1)*1000:.2f}ms")

            # ===== 2. 从PICO获取数据（包含Manus手指数据）=====
            t2 = time.time()
            head_rmat, left_pose, right_pose, left_qpos, right_qpos, waist_vx, waist_vz, foot_yaw = (
                self.teleoperator.step(full_head=True)
            )
            # print(f"[TIMING] teleoperator.step (PICO+Manus): {(time.time() - t2)*1000:.2f}ms")

            # ===== 3. 处理PICO速度和旋转 =====
            t3 = time.time()
            cmd_vx, cmd_vy, cmd_yaw = self.process_pico_locomotion(waist_vx, waist_vz, foot_yaw)
            # print(f"[TIMING] process_pico_locomotion: {(time.time() - t3)*1000:.2f}ms")

            # 更新vx, vy, vyaw和target_yaw（用于observation）
            self.vx = cmd_vx
            self.vy = cmd_vy
            self.target_yaw = cmd_yaw  # 保存target_yaw，供replay/inference模式使用
            
            current_h = self.torso_height
            current_rpy = np.array([self.torso_roll, self.torso_pitch, self.torso_yaw], dtype=np.float64)

            # new_h, new_rpy = self.body_ik.solve_lower_ik(
            #     self.motorstate, self.odom_pos, self.quat, left_pose, right_pose, head_rmat, current_h, current_rpy
            # )

            continuous_rot = Rotation.from_euler('xyz', [current_rpy[0], current_rpy[1], current_rpy[2]])
            continuous_quat_xyzw = continuous_rot.as_quat()  # [x, y, z, w]
            continuous_quat_wxyz = np.array([
                continuous_quat_xyzw[3],  # w
                continuous_quat_xyzw[0],  # x
                continuous_quat_xyzw[1],  # y
                continuous_quat_xyzw[2]   # z
            ])

            # ===== 4. 下半身IK求解（Lower body IK）=====
            t4 = time.time()
            new_h, new_rpy, qpos_new = self.body_ik.solve_lower_ik(
                self.motorstate, self.odom_pos, continuous_quat_wxyz,
                left_pose, right_pose, head_rmat, current_h, current_rpy,
                q_start=self.prev_ik_q
            )
            # print(f"[TIMING] solve_lower_ik: {(time.time() - t4)*1000:.2f}ms")

            # 保存本帧IK的解，供下一帧使用
            self.prev_ik_q = qpos_new.copy()

            # ===== 处理torso RPY（考虑身体旋转） =====
            if self.teleop_initialized:
                # IK解出的torso RPY（世界坐标系）
                ik_roll_rad = new_rpy[0]
                ik_pitch_rad = new_rpy[1]
                ik_yaw_rad = new_rpy[2]

                # 第一帧：保存IK解出的RPY作为offset
                if self.need_set_rpy_offset:
                    self.torso_roll_offset = ik_roll_rad
                    self.torso_pitch_offset = ik_pitch_rad
                    self.torso_yaw_offset = ik_yaw_rad
                    self.need_set_rpy_offset = False
                    logger.info(f"[First Frame] Setting torso_rpy_offset = R:{np.rad2deg(self.torso_roll_offset):.2f}° P:{np.rad2deg(self.torso_pitch_offset):.2f}° Y:{np.rad2deg(self.torso_yaw_offset):.2f}°")

                # 所有帧（包括第一帧）：减去offset，让第一帧的RPY都为0
                ik_roll_relative = ik_roll_rad - self.torso_roll_offset
                ik_pitch_relative = ik_pitch_rad - self.torso_pitch_offset
                ik_yaw_relative = ik_yaw_rad - self.torso_yaw_offset

                # 计算相对于初始foot_yaw的旋转量
                relative_foot_yaw = foot_yaw - self.initial_foot_yaw
                foot_yaw_delta_rad = np.deg2rad(relative_foot_yaw)

                # 计算torso相对于身体的yaw：(IK解 - offset) + 人转动的角度
                torso_yaw_corrected_rad = ik_yaw_relative + foot_yaw_delta_rad

                # 归一化到[-pi, pi]
                torso_yaw_corrected = (torso_yaw_corrected_rad + np.pi) % (2 * np.pi) - np.pi

                # 如果正在进行身体旋转，使用冻结的torso yaw
                if self.is_body_rotating:
                    torso_yaw_final = self.frozen_torso_yaw
                else:
                    torso_yaw_final = torso_yaw_corrected

                # 检测机器人是否到达旋转目标
                self.process_torso_after_rotation(ik_yaw_rad, foot_yaw)
            else:
                # Teleop未初始化时（不应该发生），直接使用IK结果
                ik_roll_relative = new_rpy[0]
                ik_pitch_relative = new_rpy[1]
                torso_yaw_final = new_rpy[2]
                logger.warning("Teleop not initialized, using raw IK RPY")

            self.torso_height = new_h
            self.torso_roll = ik_roll_relative  # 使用减去offset后的值
            self.torso_pitch = ik_pitch_relative  # 使用减去offset后的值
            self.torso_yaw = torso_yaw_final  # 旋转中用冻结值，非旋转用校正值（已经是相对值）

            final_rpy = np.array([self.torso_roll, self.torso_pitch, self.torso_yaw])

            # ===== 5. 获取IK observation（包含adapter inference）=====
            t5 = time.time()
            self.get_ik_observation()
            # print(f"[TIMING] get_ik_observation: {(time.time() - t5)*1000:.2f}ms")

            # ===== 6. 全身IK + Policy推理 =====
            t6 = time.time()
            pd_target, pd_tauff, raw_action = self.body_ik.solve_whole_body_ik(left_pose, right_pose, current_lr_arm_q, current_lr_arm_dq, self.observation, self.extra_hist)
            # print(f"[TIMING] solve_whole_body_ik (policy): {(time.time() - t6)*1000:.2f}ms")

            self.last_action = np.concatenate([raw_action.copy(), (self.motorstate - self.default_dof_pos)[15:] / self.action_scale])

            vx = self.vx
            vy = self.vy

            dyaw = self.dyaw
            target_yaw = self.target_yaw


            ik_time = time.time()

            # ===== 7. 发送电机命令 =====
            t7 = time.time()
            # logger.debug(f"Master: moving motor {sol_q}")
            if self.safelySetMotor(pd_target, last_pd_target, pd_tauff):
                last_pd_target = pd_target
            else:
                continue
            # print(f"[TIMING] safelySetMotor: {(time.time() - t7)*1000:.2f}ms")

            # ===== 8. 设置手指电机 =====
            t8 = time.time()
            if self.robot == "h1":
                self.setHandMotors(right_qpos, left_qpos)
            elif self.robot == "g1":
                with self.dual_hand_data_lock:
                    self.hand_shm_array[0:7] = left_qpos
                    self.hand_shm_array[7:14] = right_qpos
            # print(f"[TIMING] setHandMotors: {(time.time() - t8)*1000:.2f}ms")

            # ===== 9. 写数据到文件 =====
            t9 = time.time()
            # logger.debug("Master: writing data")
            # logger.debug(f"Master: head_rmat: {head_rmat}")
            self.ik_writer.write_data(
                right_qpos,
                left_qpos,
                motor_time,
                ik_time,
                pd_target,
                pd_tauff,
                head_rmat,
                left_pose,
                right_pose,
                new_h,
                final_rpy,
                vx,
                vy,
                dyaw,
                target_yaw
            )
            # print(f"[TIMING] ik_writer.write_data: {(time.time() - t9)*1000:.2f}ms")

            end_time = time.time()

            loop_time = end_time - start_time
            # print(f"{'='*60}")
            # print(f"[TIMING] *** TOTAL LOOP TIME: {loop_time*1000:.2f}ms ***")
            # print(f"{'='*60}\n")

            delta_time = CONTROL_DELAY - loop_time
            if delta_time > 0:
                time.sleep(delta_time)
            else:
                pass
                print(f"[WARNING] Loop time exceeds target: {loop_time*1000:.2f}ms > {CONTROL_DELAY*1000:.2f}ms")

            # time.sleep(0.005)

        # run_session 结束后，reset teleop 状态，避免再次进入 maintain_standing 时机器人自动转向
        self.teleop_initialized = False
        logger.info("[run_session ended] Reset teleop_initialized to False")
        # self.arm_ctrl.gradually_set_weight_to_0()

    def stop(self):
        self.running = False
        if self.lidar_proc is not None:
            self.lidar_proc.cleanup()

        if self.merge_proc is not None and self.merge_proc.is_alive():
            logger.debug("Master: Waiting for merge process to complete...")
            self.merge_proc.join(timeout=10)
            if self.merge_proc.is_alive():
                logger.warning(
                    "Master: Merge process did not complete in time, terminating"
                )
                self.merge_proc.terminate()

        logger.debug("Master: shutting down h1 contorllers...")
        self.body_ctrl.shutdown()
        self.hand_ctrl.shutdown()
        logger.debug("Master: h1 controlleers shutdown")
        logger.info("Master: Stopping all threads ended!")

    def reset(self):
        logger.info("Master: Resetting RobotTaskmaster...")
        if self.running:
            self.stop()
        logger.info("Master: Clearing stop event...")
        # self.kill_event.clear()  # TODO: create a new one?

        self.hand_ctrl.reset()
        self.body_ctrl.reset()
        self.first = True
        self.running = False

        self.robot_shm_array[:] = 0

        self.ik_writer = IKDataWriter(self.shared_data["dirname"])

        logger.info("RobotTaskmaster has been reset and is ready to start again.")

    def merge_data(self):
        if self.ik_writer is not None:
            self.ik_writer.close()

        if self.merge_proc is not None and self.merge_proc.is_alive():
            logger.debug(
                "Master: Previous merge process still running, not starting a new one"
            )
            return

        def merge_process():
            merger = DataMerger(self.shared_data["dirname"])
            merger.merge_json()

        self.merge_proc = Process(target=merge_process)
        self.merge_proc.daemon = True
        self.merge_proc.start()
        logger.debug("Master: Started merge process in background")

    def delete_last_data(self):
        # TODO: auto delete
        with open(self.shared_data["dirname"] + "/failed", "w"):
            pass

    def ctrl_whole_body(self, pred_action): # TODO: this is just a simple refactor. need to later refactor this out to RoboControllers
        """
        pred_action: np.array of shape (32,)
        """
        arm_poseList = pred_action[:14]
        hand_poseList = pred_action[14:28]
        current_lr_arm_q, current_lr_arm_dq = self.get_robot_data()
        self.torso_roll = pred_action[28]
        self.torso_pitch = pred_action[29]
        self.torso_yaw = pred_action[30]
        self.torso_height = pred_action[31]

        print("predicted torso r, p, y, h:", pred_action[28], pred_action[29], pred_action[30], pred_action[31])
        self.get_ik_observation()
        pd_target, pd_tauff, raw_action = self.body_ik.solve_whole_body_ik(
            left_wrist=None,
            right_wrist=None,
            current_lr_arm_q=current_lr_arm_q,
            current_lr_arm_dq=current_lr_arm_dq,
            observation=self.observation,
            extra_hist=self.extra_hist,
            is_teleop=False
        )
        self.last_action = np.concatenate([raw_action.copy(), (self.motorstate - self.default_dof_pos)[15:] / self.action_scale])
        pd_target[15:] = arm_poseList
        pd_tauff[15:] = self.get_tauer(np.array(arm_poseList))

        with self.dual_hand_data_lock:
            self.hand_shm_array[:] = hand_poseList

        self.body_ctrl.ctrl_whole_body(pd_target[15:], pd_tauff[15:], pd_target[:15], pd_tauff[:15])

