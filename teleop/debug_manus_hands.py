import numpy as np
import threading
import zmq
import time

# 如果你本地环境没有这个库，请确保路径正确或临时注释掉 retargeting 相关逻辑
try:
    from robot_control.hand_retargeting import HandRetargeting, HandType
except ImportError:
    print("Warning: robot_control.hand_retargeting not found. Only raw data will be shown.")
    HandRetargeting = None

# 核心常量：从 Manus/Vuer 坐标系到 Unitree 手部坐标系的转换矩阵
M_to_unitree_hand = np.array([
    [0, 1, 0, 0], 
    [0, 0, -1, 0], 
    [1, 0, 0, 0], 
    [0, 0, 0, 1]
])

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
        self.socket.setsockopt(zmq.CONFLATE, 1) # 只保留最新一帧
        self.socket.connect(address)

        self._lock = threading.Lock()
        self._left_xyz = None   # shape (25,3)
        self._right_xyz = None  # shape (25,3)
        self._running = True

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print(f"Manus Receiver started on {address}")

    def _parse_skeleton_176(self, data_176):
        """25 bones * (x,y,z,qx,qy,qz,qw) = 175 floats + 1 SN"""
        floats = list(map(float, data_176[1:]))
        arr = np.asarray(floats, dtype=np.float32).reshape(25, 7)
        return arr[:, :3] # 返回 xyz (25, 3)

    def _loop(self):
        while self._running:
            try:
                msg = self.socket.recv()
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
                        # 同时包含双手数据
                        left_parts = parts[0:176]
                        right_parts = parts[176:352]
                        
                        for p in [left_parts, right_parts]:
                            sn = p[0]
                            xyz = self._parse_skeleton_176(p)
                            if sn == self.left_glove_sn:
                                self._left_xyz = xyz
                            elif sn == self.right_glove_sn:
                                self._right_xyz = xyz
            except Exception as e:
                print(f"Receive Error: {e}")
                break

    def get_latest(self):
        with self._lock:
            if self._left_xyz is None or self._right_xyz is None:
                return None, None
            return self._left_xyz.copy(), self._right_xyz.copy()

    def stop(self):
        self._running = False
        self.socket.close()

def main():
    # 1. 初始化接收器
    receiver = ManusSkeletonReceiver(
        address="tcp://localhost:8000",
        left_glove_sn="85ab6e24",
        right_glove_sn="c152afa7"
    )

    # # 2. 初始化重定向器 (如果库可用)
    retargeter = None
    if HandRetargeting is not None:
        try:
            retargeter = HandRetargeting(HandType.UNITREE_DEX3)
            print("Hand Retargeting system initialized.")
        except Exception as e:
            print(f"Failed to init retargeter: {e}")

    print("Starting debug loop. Press Ctrl+C to stop.\n")

    try:
        while True:
            retargeter = HandRetargeting(
                HandType.UNITREE_DEX3
            )
            manus_left, manus_right = receiver.get_latest()

            if manus_left is not None and manus_right is not None:
                # --- 核心矩阵变换逻辑 ---
                # 构造齐次坐标 (4, 25)
                left_mat = np.concatenate([manus_left.T, np.ones((1, 25))])
                right_mat = np.concatenate([manus_right.T, np.ones((1, 25))])

                # 应用 T_to_unitree_hand 变换并转回 (25, 3)
                unitree_left_hand = (M_to_unitree_hand @ left_mat)[0:3, :].T
                unitree_right_hand = (M_to_unitree_hand @ right_mat)[0:3, :].T

                # 提取关键点: thumb, index, middle
                tip_idx = [24, 5, 10]
                ref_left = unitree_left_hand[tip_idx].copy()
                ref_right = unitree_right_hand[tip_idx].copy()

                # 应用代码中的缩放偏移 (Scale)
                for ref in [ref_left, ref_right]:
                    ref[0] *= 1.15
                    ref[1] *= 1.05
                    ref[2] *= 0.95

                # --- 重定向 (Retargeting) ---
                if retargeter:
                    # 获取右手的硬件映射目标位置
                    left_q = retargeter.left_retargeting.retarget(ref_left)[
                        retargeter.right_dex_retargeting_to_hardware
                    ]
                    right_q = retargeter.right_retargeting.retarget(ref_right)[
                        retargeter.right_dex_retargeting_to_hardware
                    ]
                    
                    print(f"--- Manus Debug ---")
                    # print("left_q:", left_q)
                    print("right_q:", right_q)
                else:
                    print(f"Raw Ref Right (first tip): {np.round(ref_right[0], 4)}")

            else:
                print("Waiting for Manus data (check ZMQ address and SNs)...", end='\r')

            time.sleep(0.03) # 10Hz 刷新

    except KeyboardInterrupt:
        print("\nStopping...")
        receiver.stop()

if __name__ == "__main__":
    main()