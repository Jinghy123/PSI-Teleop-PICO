import json
import lzma
import os
import pickle
import queue
import socket
import struct
import sys
import threading
import time
from multiprocessing import Event, Lock, Manager, Process, Queue, shared_memory
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import zmq
import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib

from utils.logger import logger
from vr_pico import VuerTeleop
from writers import AsyncImageWriter, AsyncWriter

# from turbojpeg import TJPF_BGR, TurboJPEG


FREQ = 30
DELAY = 1 / FREQ

from constants import *

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

# Initialize GStreamer
Gst.init(None)


class PicoBridge:
    """Handles RGB streaming to PICO VR headset via GStreamer and TCP."""

    def __init__(self, pico_queue, server_port=12345):
        self.pico_queue = pico_queue
        self.server_port = server_port
        self.client_socket = None
        self.server_socket = None
        self.pipeline = None
        self.appsrc = None
        self.running = True
        self.streaming = False
        self.pipeline_ready = False
        self.lock = threading.Lock()

        # Strict size check: 1920 * 1080 * 3 = 6,220,800 bytes
        self.TARGET_WIDTH = 1920
        self.TARGET_HEIGHT = 1080
        self.CHANNELS = 3
        self.EXPECTED_SIZE = self.TARGET_WIDTH * self.TARGET_HEIGHT * self.CHANNELS
        self.FPS = 30

        logger.info(f"PicoBridge initialized, will listen on port {server_port}")

    def connection_loop(self):
        """Accepts TCP connections from PICO clients (server mode)."""
        # Create server socket
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind(('0.0.0.0', self.server_port))
        self.server_socket.listen(1)
        self.server_socket.settimeout(3.0)  # Timeout for accept

        logger.info(f"PICO RGB streaming server listening on 0.0.0.0:{self.server_port}")
        logger.info(f"PICO should connect to PC_IP:{self.server_port}")

        while self.running:
            # If already streaming, just wait
            if self.streaming:
                time.sleep(2)
                continue

            try:
                logger.info("Waiting for PICO to connect...")
                try:
                    client_sock, addr = self.server_socket.accept()
                    logger.info(f"PICO connected from {addr}! Starting Video Engine...")

                    client_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self.client_socket = client_sock

                    # Start GStreamer pipeline
                    self.start_pipeline()

                    # Mark as streaming
                    with self.lock:
                        self.streaming = True

                except socket.timeout:
                    continue

            except Exception as e:
                logger.warning(f"PICO connection error: {e}")
                self.reset_connection()
                time.sleep(1)

    def start_pipeline(self):
        """Creates and starts GStreamer pipeline for H.264 encoding."""
        self.stop_pipeline()

        # Added 'interlace-mode=progressive' to force strict layout
        pipeline_str = (
            f"appsrc name=mysource is-live=True format=time ! "
            f"video/x-raw,format=BGR,width={self.TARGET_WIDTH},height={self.TARGET_HEIGHT},"
            f"framerate={self.FPS}/1,interlace-mode=progressive ! "
            f"videoconvert ! "
            f"x264enc tune=zerolatency speed-preset=ultrafast key-int-max=15 ! "
            f"video/x-h264,profile=baseline ! "
            f"h264parse config-interval=-1 ! "
            f"video/x-h264,stream-format=byte-stream,alignment=au ! "
            f"appsink name=mysink emit-signals=True sync=False"
        )

        try:
            self.pipeline = Gst.parse_launch(pipeline_str)
            self.appsrc = self.pipeline.get_by_name("mysource")
            appsink = self.pipeline.get_by_name("mysink")
            appsink.connect("new-sample", self.on_encoded_frame)

            self.pipeline.set_state(Gst.State.PLAYING)
            self.pipeline_ready = True
            logger.info("GStreamer pipeline started and ready")
        except Exception as e:
            logger.error(f"GStreamer Pipeline Error: {e}")
            self.reset_connection()

    def stop_pipeline(self):
        """Stop and clean up GStreamer pipeline."""
        self.pipeline_ready = False
        if self.pipeline:
            self.pipeline.set_state(Gst.State.NULL)
            self.pipeline = None
        self.appsrc = None

    def reset_connection(self):
        """Reset connection state when error occurs."""
        if self.streaming:
            logger.warning("Connection lost. Resetting...")

        with self.lock:
            self.streaming = False
            self.pipeline_ready = False

        if self.client_socket:
            try:
                self.client_socket.close()
            except:
                pass
            self.client_socket = None

        self.stop_pipeline()

    def on_encoded_frame(self, sink):
        """Callback when H.264 frame is ready - send via TCP to PICO."""
        if not self.streaming:
            return Gst.FlowReturn.ERROR

        sample = sink.emit("pull-sample")
        buf = sample.get_buffer()
        result, map_info = buf.map(Gst.MapFlags.READ)

        if result:
            try:
                data = map_info.data
                length = len(data)
                # Use big-endian ('>I') to match original StrictBridge
                header = struct.pack('>I', length)
                self.client_socket.sendall(header + data)
            except (BrokenPipeError, ConnectionResetError, OSError) as e:
                logger.warning(f"Send error: {e}")
                self.reset_connection()
                return Gst.FlowReturn.ERROR
            except Exception as e:
                logger.error(f"Unexpected send error: {e}")
                self.reset_connection()
                return Gst.FlowReturn.ERROR
            finally:
                buf.unmap(map_info)

        return Gst.FlowReturn.OK

    def queue_feeder(self):
        """Reads RGB frames from queue and pushes to GStreamer pipeline."""
        logger.info("PICO queue feeder started")

        frame_duration_ns = int(1000000000 / self.FPS)
        timestamp = 0
        HALF_WIDTH = self.TARGET_WIDTH // 2

        while self.running:
            # Wait for pipeline to be ready
            if not self.streaming or not self.pipeline_ready or self.appsrc is None:
                time.sleep(0.1)
                continue

            try:
                # Blocking wait for RGB frame from main data collection loop
                rgb_array = self.pico_queue.get(timeout=0.1)

                if rgb_array is None:
                    continue

                # 1. Resize to Half-Width
                eye_view = cv2.resize(rgb_array, (HALF_WIDTH, self.TARGET_HEIGHT),
                                     interpolation=cv2.INTER_LINEAR)

                # 2. Stack Side-by-Side (stereo)
                stereo_img = np.hstack((eye_view, eye_view))

                # 3. FORCE CONTIGUOUS MEMORY (Crucial Step)
                # If memory is fragmented, GStreamer reads garbage bytes
                stereo_img = np.ascontiguousarray(stereo_img)

                # 4. STRICT SIZE CHECK
                data = stereo_img.tobytes()
                if len(data) != self.EXPECTED_SIZE:
                    logger.warning(f"Size Mismatch! Expected {self.EXPECTED_SIZE}, got {len(data)}")
                    continue

                # 5. Create Buffer using Wrapped Memory (Faster & Safer)
                buf = Gst.Buffer.new_wrapped(data)

                buf.pts = timestamp
                buf.duration = frame_duration_ns
                timestamp += frame_duration_ns

                retval = self.appsrc.emit("push-buffer", buf)
                if retval != Gst.FlowReturn.OK:
                    # Don't spam logs, pipeline might be transitioning
                    pass

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error in PICO queue feeder: {e}")
                time.sleep(0.1)

    def run(self):
        """Main entry point - starts connection and queue feeder threads."""
        # Start connection manager thread (will start pipeline when PICO connects)
        connection_thread = threading.Thread(target=self.connection_loop, daemon=True)
        connection_thread.start()

        # Start queue feeder thread
        feeder_thread = threading.Thread(target=self.queue_feeder, daemon=True)
        feeder_thread.start()

        # Run GLib MainLoop in current thread
        try:
            loop = GLib.MainLoop()
            loop.run()
        except KeyboardInterrupt:
            logger.info("PicoBridge interrupted")
        finally:
            self.shutdown()

    def shutdown(self):
        """Clean shutdown of pipeline and connections."""
        logger.info("Shutting down PicoBridge...")
        self.running = False

        with self.lock:
            self.streaming = False
            self.pipeline_ready = False

        self.stop_pipeline()

        if self.client_socket:
            try:
                self.client_socket.close()
            except:
                pass

        if self.server_socket:
            try:
                self.server_socket.close()
            except:
                pass

        logger.info("PicoBridge shutdown complete")


class TeleoperatorProcess:
    def __init__(self, teleop_shm_array, kill_event):
        self.teleop_shm_array = teleop_shm_array
        self.kill_event = kill_event

        # Pass the shared memory name so that VuerTeleop attaches to the same memory
        # Note: vr_pico.VuerTeleop doesn't take hand config file, it uses Manus directly
        self.teleoperator = VuerTeleop()

    def _step_loop(self):
        """Thread that repeatedly calls teleoperator.step() and updates shared state."""
        while not self.kill_event.is_set():
            # logger.debug("Teleoperator: starting to step")
            # vr_pico returns 8 values, but we only use the first 5 for worker
            head_rmat, left_pose, right_pose, left_qpos, right_qpos, waist_vx, waist_vz, foot_yaw = (
                self.teleoperator.step(full_head=True)
            )
            # logger.debug("Teleoperator: finished stepping")
            self.teleop_shm_array[0:16] = head_rmat.flatten()
            self.teleop_shm_array[16:32] = left_pose.flatten()
            self.teleop_shm_array[32:48] = right_pose.flatten()
            self.teleop_shm_array[48:55] = np.array(left_qpos).flatten()
            self.teleop_shm_array[55:62] = np.array(right_qpos).flatten()
            time.sleep(0.01)

    def run(self):
        # logger.info(f"Teleoperator process started with PID {os.getpid()}")
        # Start teleoperator stepping in separate thread
        step_thread = threading.Thread(target=self._step_loop, daemon=True)
        step_thread.start()

        try:
            while not self.kill_event.is_set():
                time.sleep(0.1)
        except Exception as e:
            logger.error(f"Teleoperator process encountered an error: {e}")
        finally:
            logger.info("Teleoperator process shutting down")
            self.kill_event.set()
            step_thread.join()
            self.teleoperator.shutdown()
            logger.info("Teleoperator process exited")


class RobotDataWorker:
    def __init__(self, shared_data, robot_shm_array, teleop_shm_array, robot="h1"):
        self.robot = robot
        self.shared_data = shared_data
        self.kill_event = shared_data["kill_event"]
        self.session_start_event = shared_data["session_start_event"]
        self.end_event = shared_data["end_event"]  # TODO: redundent
        # self.h1_lock = Lock()
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        if robot == "h1":
            self.socket.connect("tcp://192.168.123.162:5556")
        else:
            self.socket.connect("tcp://192.168.123.164:5556")

        self.robot_shm_array = robot_shm_array
        self.teleop_shm_array = teleop_shm_array
        self.depth_kill_event = Event()
        self.teleop_kill_event = Event()
        self.pico_kill_event = Event()

        self.depth_queue = Queue()
        self.async_image_writer = AsyncImageWriter()

        self.depth_proc = Process(
            target=self.depth_writer_process,
            args=(self.depth_queue, self.depth_kill_event),
        )

        # PICO RGB streaming queue (maxsize=1 for non-blocking latest frame only)
        self.pico_queue = Queue(maxsize=1)

        # Start teleoperator process (PICO tracker + Manus data collection)
        self.teleop_proc = Process(
            target=self._run_teleoperator_process,
            args=(
                self.teleop_shm_array,
                self.teleop_kill_event,
            ),
        )
        self.teleop_proc.start()
        logger.debug(
            f"Worker started teleoperator process with PID {self.teleop_proc.pid}"
        )

        # Start PICO RGB streaming thread
        self.pico_thread = threading.Thread(
            target=self._pico_stream_worker,
            args=(self.pico_queue, self.pico_kill_event),
            daemon=True
        )
        self.pico_thread.start()
        logger.info("Worker started PICO RGB streaming thread")

        # resetable vars
        self.frame_idx = 0
        self.last_robot_data = None
        self.robot_data_writer = None

    def _run_teleoperator_process(self, teleop_shm_array, kill_event):
        teleop_process = TeleoperatorProcess(teleop_shm_array, kill_event)
        teleop_process.run()

    def _pico_stream_worker(self, pico_queue, kill_event):
        """Worker thread for PICO RGB streaming via GStreamer."""
        try:
            pico_bridge = PicoBridge(pico_queue)
            pico_bridge.run()
        except Exception as e:
            logger.error(f"PICO stream worker encountered an error: {e}")
        finally:
            logger.info("PICO stream worker exited")

    def depth_writer_process(self, depth_queue, kill_event):
        while not kill_event.is_set():
            try:
                filename, depth_array = depth_queue.get(timeout=0.5)
                # buffer = io.BytesIO()
                # np.save(buffer, depth_array)
                # depth_bytes = buffer.getvalue()
                compressed_data = lzma.compress(depth_array.tobytes(), preset=0)
                with open(filename, "wb") as f:
                    f.write(compressed_data)
            except queue.Empty:
                continue

    def dump_state(self, filename=None):
        """Dump current system state for debugging"""
        if filename is None:
            filename = f"debug_dump_{time.strftime('%Y%m%d_%H%M%S')}.pkl"

        state = {
            "h1_data": self.robot_shm_array.copy(),
            "teleop_data": self.teleop_shm_array.copy(),
            "frame_idx": self.frame_idx if hasattr(self, "frame_idx") else None,
            "timestamp": time.time(),
        }

        with open(filename, "wb") as f:
            pickle.dump(state, f)
        logger.info(f"State dumped to {filename}")

    def _sleep_until_mod33(self, time_curr):
        integer_part = int(time_curr)
        decimal_part = time_curr - integer_part
        ms_part = int(decimal_part * 1000) % 100

        next_ms_part = ((ms_part // 33) + 1) * 33 % 100
        hundred_ms_part = int(decimal_part * 10 % 10)
        if next_ms_part == 32:
            hundred_ms_part += 1

        next_capture_time = integer_part + next_ms_part / 1000 + hundred_ms_part / 10
        if (next_capture_time - time_curr) < 0:
            next_capture_time += 1
        time.sleep(next_capture_time - time_curr)

    def _recv_zmq_frame(self) -> Tuple[Any, Any, Any]:
        logger.debug("worker: start sending request")
        self.socket.send(b"get_frame")

        rgb_bytes, ir_bytes, depth_bytes = (
            self.socket.recv_multipart()
        )  # resource leak due to blocking?
        logger.debug("worker: recv request")

        rgb_array = np.frombuffer(rgb_bytes, np.uint8)
        ir_array = np.frombuffer(ir_bytes, np.uint8)
        depth_array = np.frombuffer(depth_bytes, np.uint16).reshape((480, 640))
        logger.debug("worker: processed depth array")

        return rgb_array, ir_array, depth_array

    def extract_usable(self, row):
        """
        Extract usable pressure readings from a row using fixed index patterns.

        Pattern:
          - Type A row: if the first element is valid (not 0 or 30000), use indices [0, 2, 9, 11]
          - Type B row: if the first element is waste but index 3 is valid, use indices [3, 6, 8]
          - Otherwise, return None (i.e. the row contains no usable data)
        """
        # Check if the row is completely waste
        if all(val in (0.0, 30000.0) for val in row):
            return None, None

        # Type A: valid if the first element is not a waste value
        if row[0] not in (0.0, 30000.0):
            usable = [row[i] for i in [0, 2, 9, 11]]
            sensor_type = "A"
        # Type B: use alternative fixed indices if index 3 is valid
        elif row[3] not in (0.0, 30000.0):
            usable = [row[i] for i in [3, 6, 8]]
            sensor_type = "B"
        else:
            # No valid data found based on fixed positions
            return None, None

        return sensor_type, usable

    def format_pressure_data(self, data):
        sensors = []
        for idx, row in enumerate(data, start=1):
            sensor_type, readings = self.extract_usable(row)
            if readings is not None:
                sensors.append(
                    {
                        "sensor_id": idx,
                        "sensor_type": sensor_type,
                        "usable_readings": readings,
                    }
                )
        return sensors

    def get_robot_data(self, time_curr):
        logger.debug(f"worker: starting to get robot data")
        # with self.h1_lock:
        robot_data = self.robot_shm_array.copy()

        # Define starting indices for each data section
        if self.robot == "h1":
            robot_sizes = H1_sizes
        elif self.robot == "g1":
            robot_sizes = G1_sizes

        leg_start = 0
        arm_start = robot_sizes.LEG_STATE_SIZE
        hand_start = arm_start + robot_sizes.ARM_STATE_SIZE
        imu_start = hand_start + robot_sizes.HAND_STATE_SIZE

        # Extract individual components
        legstate = robot_data[leg_start:arm_start]
        armstate = robot_data[arm_start:hand_start]
        handstate = robot_data[hand_start:imu_start]

        # Extract IMU data
        imu_accelerometer_start = imu_start + robot_sizes.IMU_QUATERNION_SIZE
        imu_gyroscope_start = (
            imu_accelerometer_start + robot_sizes.IMU_ACCELEROMETER_SIZE
        )
        imu_rpy_start = imu_gyroscope_start + robot_sizes.IMU_GYROSCOPE_SIZE
        imu_rpy_end = imu_rpy_start + robot_sizes.IMU_RPY_SIZE


        imustate = {
            "quaternion": robot_data[imu_start:imu_accelerometer_start].tolist(),
            "accelerometer": robot_data[
                imu_accelerometer_start:imu_gyroscope_start
            ].tolist(),
            "gyroscope": robot_data[imu_gyroscope_start:imu_rpy_start].tolist(),
            "rpy": robot_data[imu_rpy_start:imu_rpy_end].tolist(),
        }
        
        # Extract ODOM data
        odom_velocity_start = imu_rpy_end + robot_sizes.ODOM_POSITION_SIZE
        odom_rpy_start = odom_velocity_start + robot_sizes.ODOM_VELOCITY_SIZE
        odom_quat_start = odom_rpy_start + robot_sizes.ODOM_RPY_SIZE
        odom_quat_end = odom_quat_start + robot_sizes.ODOM_QUATERNION_SIZE

        odomstate = {
            "position": robot_data[imu_rpy_end:odom_velocity_start].tolist(),
            "velocity": robot_data[odom_velocity_start:odom_rpy_start].tolist(),
            "rpy": robot_data[odom_rpy_start:odom_quat_start].tolist(),
            "quat": robot_data[odom_quat_start:odom_quat_end].tolist(),
        }

        pressure_state = None
        if self.robot == "g1":
            pressure_state = robot_data[
                imu_rpy_end : imu_rpy_end + robot_sizes.HAND_PRESS_SIZE
            ]

        robot_data = {
            "time": time_curr,
            "robot_type": self.robot,
            "states": {
                "arm_state": armstate.tolist(),
                "leg_state": legstate.tolist(),
                "hand_state": handstate.tolist(),
                "hand_pressure_state": (
                    self.format_pressure_data(pressure_state.reshape(18, 12).tolist())
                    if pressure_state is not None
                    else None
                ),
                "imu": imustate,
                "odometry": odomstate,
            },
            "actions": None,
            "image": f"color/frame_{self.frame_idx:06d}.jpg",
            "depth": f"depth/frame_{self.frame_idx:06d}.npy.lzma",
            "lidar": None,
        }
        # logger.debug(f"worker: finish getting robot data")
        return robot_data

    def start(self):
        # logger.debug(f"Worker: Process ID (PID) {os.getpid()}")
        # self.teleop_proc.start()
        self.depth_proc.start()
        try:
            while not self.end_event.is_set():
                # Preview mode: Stream RGB to PICO without recording
                logger.info(
                    "Worker: entering preview mode - streaming to PICO without recording."
                )
                while not self.session_start_event.is_set() and not self.end_event.is_set():
                    try:
                        rgb_array, _, _ = self._recv_zmq_frame()
                        self._send_rgb_to_pico(rgb_array)
                        time.sleep(0.033)  # 30Hz preview rate
                    except Exception as e:
                        logger.warning(f"Worker: preview mode error: {e}")
                        time.sleep(0.1)

                # Session mode: Stream to PICO + Record data
                if not self.end_event.is_set():
                    logger.info("Worker: starting new session (recording enabled).")
                    self.run_session()
                    self.async_image_writer.close()
                    self.async_image_writer = AsyncImageWriter()
        finally:
            self.socket.close()
            self.context.term()

            # Stop PICO RGB streaming thread
            self.pico_kill_event.set()
            self.pico_thread.join(timeout=2)
            logger.info("Worker: PICO streaming thread joined.")

            # Stop teleoperator process (PICO tracker + Manus data)
            self.teleop_kill_event.set()
            self.teleop_proc.join()
            logger.info("Worker: teleoperator process joined.")

            # Stop depth writer process
            self.depth_kill_event.set()
            self.depth_proc.join()
            logger.info("Worker: exited")

    def _write_image_data(self, rgb_array, depth_array):
        logger.debug("Worker: writing robot data")

        color_filename = os.path.join(
            self.shared_data["dirname"], f"color/frame_{self.frame_idx:06d}.jpg"
        )
        depth_filename = os.path.join(
            self.shared_data["dirname"], f"depth/frame_{self.frame_idx:06d}.npy.lzma"
        )

        if rgb_array is not None and depth_array is not None:
            self.async_image_writer.write_image(color_filename, rgb_array)
            self.depth_queue.put((depth_filename, depth_array))
            logger.debug(
                f"Saved color frame to {color_filename} and depth frame to {depth_filename}"
            )
        else:
            logger.error(f"failed to save image {self.frame_idx}")

    def _write_robot_data(self, rgb_array, depth_array, reuse=False):
        logger.debug(f"Worker: writing robot data")
        self._write_image_data(rgb_array, depth_array)

        robot_data = self.get_robot_data(time.time())

        if reuse:
            self.last_robot_data["time"] = time.time()
            self.robot_data_writer.write(json.dumps(robot_data))
        else:
            if self.robot_data_writer is not None:
                self.robot_data_writer.write(json.dumps(robot_data))
        self.last_robot_data = robot_data
        self.frame_idx += 1

    def _send_rgb_to_pico(self, rgb_array):
        """Send RGB frame to PICO streaming thread (non-blocking)."""
        try:
            # Use put_nowait to avoid blocking main loop
            # If queue is full, old frame is dropped automatically (maxsize=1)
            self.pico_queue.put_nowait(rgb_array.copy())
        except queue.Full:
            # Queue full, drop this frame to maintain real-time streaming
            pass

    def _session_init(self):
        if "dirname" not in self.shared_data:
            logger.error("Worker: failed to get dirname")
            exit(-1)
        self.robot_data_writer = AsyncWriter(
            os.path.join(self.shared_data["dirname"], "robot_data.jsonl")
        )

    def process_data(self):
        logger.debug("request frame")
        rgb_array, ir_array, depth_array = self._recv_zmq_frame()
        logger.debug("got frame")
        # Send RGB to PICO VR headset for real-time display
        self._send_rgb_to_pico(rgb_array)
        time_curr = time.time()

        # logger.debug(f"Worker: got image")
        if self.is_first:
            self.is_first = False
            time.sleep(0.2)  # wait for master to populate data
            self._sleep_until_mod33(time.time())
            self.initial_capture_time = time.time()
            self._write_robot_data(rgb_array, depth_array)
            logger.debug(f"Worker: initial_capture_time is {self.initial_capture_time}")
            return

        next_capture_time = self.initial_capture_time + self.frame_idx * DELAY
        time_curr = time.time()
        logger.debug(
            f"[worker process] next_capture_time - time_curr: {next_capture_time - time_curr}"
        )

        if next_capture_time - time_curr >= 0:
            time.sleep(next_capture_time - time_curr)
            self._write_robot_data(rgb_array, depth_array)
        else:
            logger.warning(
                "worker: runner did not finish within 33ms, reusing previous data"
            )
            if self.last_robot_data is not None:
                self._write_robot_data(rgb_array, depth_array, reuse=True)
            else:
                logger.error("worker: no previous data available, generating null data")
                self._write_robot_data(None, None, reuse=True)

    def run_session(self):
        self._session_init()
        self.is_first = True
        try:
            while not self.kill_event.is_set():
                logger.debug("Worker: entering main loop")
                self.process_data()
                # self.robot_data_writer.close()
                # self.robot_data_writer = AsyncWriter(
                #     os.path.join(self.shared_data["dirname"], "robot_data.jsonl")
                # )
                logger.debug("Worker: initing robot_data_writer")

        # except Exception as e:
        #     logger.error(f"robot_data_worker encountered an error: {e}")

        finally:
            logger.info("Worker begin exiting.")
            # TODO: flush the buffer?
            # self.teleop_thread.join(1)
            logger.info("Worker: teleop thread joined.")
            self.robot_data_writer.close()
            logger.info("Worker: writer closed.")
            self.reset()
            logger.info("Worker: closing async image writer.")
            if hasattr(self, "async_image_writer"):
                self.async_image_writer.close()
                logger.info("Worker: async image writer closed.")

            logger.info("Worker process has exited.")

    def reset(self):
        self.frame_idx = 0
        self.initial_capture_time = None
