"""
Read Manus glove skeleton data over ZMQ and expose it via clear enums.
No dependency on OpenTeleVision or Vision Pro; Manus only.
"""

import os
import sys
import threading
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import yaml
import zmq

# InspireHand: ensure inspire_hands package is on path when running from this repo
_teleop_root = Path(__file__).resolve().parent
_inspire_root = _teleop_root.parent.parent / "inspire_hands"
if _inspire_root.exists() and str(_inspire_root) not in sys.path:
    sys.path.insert(0, str(_inspire_root))
from inspire_hand import InspireHand
from inspire_hand.hand import FingerID


# -----------------------------------------------------------------------------
# Enums (no magic indices)
# -----------------------------------------------------------------------------


class Hand(IntEnum):
    """Which hand."""

    LEFT = 0
    RIGHT = 1


class Finger(IntEnum):
    """Which finger (index, middle, ring, pinky). Thumb not exposed here."""

    INDEX = 0
    MIDDLE = 1
    RING = 2
    PINKY = 3


class Joint(IntEnum):
    """Which joint on a finger. Manus sends 5 nodes per finger."""

    MCP = 0   # base (knuckle) – metacarpophalangeal
    PIP = 1   # middle joint – proximal interphalangeal
    DIP = 2   # distal interphalangeal
    NTT = 3   # node between DIP and tip (Manus 5th node)
    TIP = 4   # fingertip


# -----------------------------------------------------------------------------
# Index mapping: (Finger, Joint) -> flat 0–24 index (per hand)
# Layout from MANUS SDK: Thumb 0–4, Index 5–9, Middle 10–14, Ring 15–19, Pinky 20–24
# -----------------------------------------------------------------------------

NODES_PER_FINGER = 5
THUMB_NODES = 5  # indices 0–4; we do not expose thumb in enums


def joint_to_flat_index(finger: Finger, joint: Joint) -> int:
    """Map (Finger, Joint) to the flat node index 0–24 for one hand."""
    return THUMB_NODES + finger * NODES_PER_FINGER + joint


# -----------------------------------------------------------------------------
# Structured access
# -----------------------------------------------------------------------------


def get_position(
    left_xyz: Optional[np.ndarray],
    right_xyz: Optional[np.ndarray],
    hand: Hand,
    finger: Finger,
    joint: Joint,
) -> Optional[np.ndarray]:
    """
    Return (x, y, z) as shape (3,) for the given hand/finger/joint.
    left_xyz / right_xyz are shape (25, 3). Returns None if that hand's data is missing.
    """
    arr = left_xyz if hand == Hand.LEFT else right_xyz
    if arr is None:
        return None
    idx = joint_to_flat_index(finger, joint)
    return arr[idx].copy()


def finger_fold_angle_deg(
    left_xyz: Optional[np.ndarray],
    right_xyz: Optional[np.ndarray],
    hand: Hand,
    finger: Finger,
) -> Optional[float]:
    """
    Angle at the PIP joint (middle joint) in degrees.
    Uses MCP (base), PIP (middle), TIP. Straight finger ~180°, more folded = smaller angle.
    Returns None if data missing or segments have zero length.
    """
    base_pt = get_position(left_xyz, right_xyz, hand, finger, Joint.MCP)
    mid_pt = get_position(left_xyz, right_xyz, hand, finger, Joint.PIP)
    tip_pt = get_position(left_xyz, right_xyz, hand, finger, Joint.TIP)
    if base_pt is None or mid_pt is None or tip_pt is None:
        return None
    a = mid_pt - base_pt
    b = tip_pt - mid_pt
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return None
    cos_angle = np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def finger_closedness(
    left_xyz: Optional[np.ndarray],
    right_xyz: Optional[np.ndarray],
    hand: Hand,
    finger: Finger,
) -> Optional[float]:
    """
    Single value 0 (closed/curled) to 1 (open/straight) for 1-DOF control.
    Based on the angle at PIP (MCP–PIP–TIP): curled ~90° → 0, straight ~180° → 1.
    Returns None if data missing.
    """
    angle_deg = finger_fold_angle_deg(left_xyz, right_xyz, hand, finger)
    if angle_deg is None:
        return None
    # 90° curled → 0 (closed), 180° straight → 1 (open). Clip so >180° stays 1.
    openness = (angle_deg - 90.0) / 90.0
    return float(np.clip(openness, 0.0, 1.0))


# -----------------------------------------------------------------------------
# Hand bounds (YAML): map angle in degrees to 0 (at low) .. 1000 (at high)
# -----------------------------------------------------------------------------

_FINGER_YAML_KEYS = {
    Finger.INDEX: "index",
    Finger.MIDDLE: "middle",
    Finger.RING: "ring",
    Finger.PINKY: "pinky",
}
_HAND_YAML_KEYS = {Hand.LEFT: "left", Hand.RIGHT: "right"}


def load_hand_bounds(path: Optional[os.PathLike] = None) -> Dict[str, Any]:
    """Load hand_bounds.yaml; default path is next to this script."""
    if path is None:
        path = Path(__file__).resolve().parent / "hand_bounds.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def angle_to_bounded_value(angle_deg: float, low: float, high: float) -> float:
    """Map angle (degrees) to 0 at low, 1000 at high, linear in between. Clipped to [0, 1000]. Works when high < low (inverted range)."""
    if high == low:
        return 1000.0 if angle_deg >= high else 0.0
    t = (angle_deg - low) / (high - low)
    return float(np.clip(t * 1000.0, 0.0, 1000.0))


def raw_to_bounded_value(raw: float, low: float, high: float) -> float:
    """Map raw value to 0 at low, 1000 at high, linear in between. Clipped to [0, 1000]. Works when high < low."""
    if high == low:
        return 1000.0 if raw >= high else 0.0
    t = (raw - low) / (high - low)
    return float(np.clip(t * 1000.0, 0.0, 1000.0))


def finger_bounded_value(
    left_xyz: Optional[np.ndarray],
    right_xyz: Optional[np.ndarray],
    hand: Hand,
    finger: Finger,
    bounds: Dict[str, Any],
) -> Optional[float]:
    """
    Return 0 when PIP angle equals bounds low, 1000 when equals high, linear in between.
    Uses hand_bounds.yaml structure: bounds[hand][finger]["low"] / ["high"] in degrees.
    """
    angle_deg = finger_fold_angle_deg(left_xyz, right_xyz, hand, finger)
    if angle_deg is None:
        return None
    hand_key = _HAND_YAML_KEYS[hand]
    finger_key = _FINGER_YAML_KEYS[finger]
    cfg = bounds.get(hand_key, {}).get(finger_key, {})
    low = float(cfg.get("low", 110))
    high = float(cfg.get("high", 170))
    return angle_to_bounded_value(angle_deg, low, high)


# -----------------------------------------------------------------------------
# Left thumb main joint: angle vs world UP. 0° = thumb up → value 1000, 180° = thumb down (toward pinky) → value 0
# -----------------------------------------------------------------------------

# World "up" for thumb: palm facing you, thumb up = 1000, thumb toward pinky (down) = 0. Tweak if your Manus frame differs (e.g. Z-up).
THUMB_UP_AXIS = np.array([0.0, 1.0, 0.0], dtype=np.float32)


def left_thumb_main_joint_angle_deg(
    left_xyz: Optional[np.ndarray],
) -> Optional[float]:
    """
    Angle between thumb direction and world UP, in degrees [0, 180].
    Palm facing you: thumb pointing UP → 0°; thumb pointing down (toward pinky) → 180°.
    Uses thumb nodes 0 (base) and 1 (first segment). Bounds then map 0° → 1000, 180° → 0.
    Returns None if left_xyz is missing or segment has zero length.
    """
    if left_xyz is None or len(left_xyz) < 2:
        return None
    thumb_dir = left_xyz[1] - left_xyz[0]
    nb = np.linalg.norm(thumb_dir)
    if nb < 1e-9:
        return None
    thumb_dir = thumb_dir / nb
    up = THUMB_UP_AXIS / np.linalg.norm(THUMB_UP_AXIS)
    cos_angle = np.clip(np.dot(thumb_dir, up), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))  # 0° = thumb up, 180° = thumb down


def left_thumb_main_joint_bounded_value(
    left_xyz: Optional[np.ndarray],
    bounds: Dict[str, Any],
) -> Optional[float]:
    """
    Scale left thumb main joint angle to 0–1000 using bounds.
    bounds["left"]["thumb"]["low"] = angle (deg) for value 0, ["high"] for value 1000.
    Returns None if data or bounds missing.
    """
    angle_deg = left_thumb_main_joint_angle_deg(left_xyz)
    if angle_deg is None:
        return None
    cfg = bounds.get("left", {}).get("thumb", {})
    # low = angle (deg) for value 0 (thumb down), high = angle for value 1000 (thumb up)
    low = float(cfg.get("low", 180))
    high = float(cfg.get("high", 0))
    return angle_to_bounded_value(angle_deg, low, high)


def left_thumb_tip_x_bounded_value(
    left_xyz: Optional[np.ndarray],
    bounds: Dict[str, Any],
) -> Optional[float]:
    """
    Thumb "out" vs "toward pinky" from tip_x (node4.x - node0.x), mapped to 0–1000.
    bounds["left"]["thumb"]["tip_x_low"] = tip_x when thumb out → 0,
    bounds["left"]["thumb"]["tip_x_high"] = tip_x when toward pinky → 1000.
    Returns None if left_xyz is missing.
    """
    if left_xyz is None or len(left_xyz) < 5:
        return None
    tip_x = float(left_xyz[4][0] - left_xyz[0][0])
    cfg = bounds.get("left", {}).get("thumb", {})
    low = float(cfg.get("tip_x_low", 0.020))
    high = float(cfg.get("tip_x_high", 0.028))
    return raw_to_bounded_value(tip_x, low, high)


def left_thumb_bend_value(
    left_xyz: Optional[np.ndarray],
    bounds: Dict[str, Any],
) -> Optional[int]:
    """
    Value to send to InspireHand THUMB_BEND (0–1000). Uses tip_x with inversion:
    thumb out → 1000, thumb toward pinky → 0.
    """
    raw = left_thumb_tip_x_bounded_value(left_xyz, bounds)
    if raw is None:
        return None
    return max(0, min(1000, 1000 - int(round(raw))))


# -----------------------------------------------------------------------------
# Manus ZMQ receiver (self-contained; same protocol as vr.py)
# -----------------------------------------------------------------------------


class ManusSkeletonReceiver:
    """Pulls Manus skeleton from tcp://localhost:8000; get_latest() returns (left_xyz, right_xyz) (25,3) each."""

    def __init__(
        self,
        address: str = "tcp://localhost:8000",
        left_glove_sn: str = "85ab6e24",
        right_glove_sn: str = "c152afa7",
    ):
        self.left_glove_sn = left_glove_sn
        self.right_glove_sn = right_glove_sn

        ctx = zmq.Context.instance()
        self.socket = ctx.socket(zmq.PULL)
        self.socket.setsockopt(zmq.CONFLATE, 1)
        self.socket.connect(address)

        self._lock = threading.Lock()
        self._left_xyz: Optional[np.ndarray] = None   # (25, 3)
        self._right_xyz: Optional[np.ndarray] = None  # (25, 3)
        self._running = True

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @staticmethod
    def _parse_skeleton_176(data_176: list) -> np.ndarray:
        """Parse one hand: data_176[0] = SN, then 175 floats = 25 * (x,y,z,qx,qy,qz,qw). Return xyz (25, 3)."""
        floats = list(map(float, data_176[1:]))
        arr = np.asarray(floats, dtype=np.float32).reshape(25, 7)
        return arr[:, :3].copy()

    def _loop(self) -> None:
        while self._running:
            try:
                msg = self.socket.recv()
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
                    left_parts = parts[0:176]
                    right_parts = parts[176:352]
                    left_sn = left_parts[0]
                    right_sn = right_parts[0]
                    left_xyz = self._parse_skeleton_176(left_parts)
                    right_xyz = self._parse_skeleton_176(right_parts)

                    if left_sn == self.left_glove_sn:
                        self._left_xyz = left_xyz
                    elif left_sn == self.right_glove_sn:
                        self._right_xyz = left_xyz

                    if right_sn == self.left_glove_sn:
                        self._left_xyz = right_xyz
                    elif right_sn == self.right_glove_sn:
                        self._right_xyz = right_xyz

    def get_latest(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Return (left_xyz, right_xyz), each (25, 3) or None if not yet received."""
        with self._lock:
            left = self._left_xyz.copy() if self._left_xyz is not None else None
            right = self._right_xyz.copy() if self._right_xyz is not None else None
        return left, right

    def stop(self) -> None:
        self._running = False
        try:
            self.socket.close()
        except Exception:
            pass


# -----------------------------------------------------------------------------
# Main: read and print example positions using enums
# -----------------------------------------------------------------------------


def main() -> None:
    import time

    bounds = load_hand_bounds()
    receiver = ManusSkeletonReceiver(
        address="tcp://localhost:8000",
        left_glove_sn="85ab6e24",
        right_glove_sn="c152afa7",
    )

    # InspireHand (same as set_index_finger.py)
    #hand = InspireHand(port="/dev/ttyUSB0", baudrate=115200, slave_id=1)
    #hand.open()

    print("Reading Manus on tcp://localhost:8000. Ctrl+C to stop.")
    print("Left: thumb (THUMB_BEND from tip_x, inverted) + index. Sending to InspireHand.\n")

    try:
        while True:
            left_xyz, right_xyz = receiver.get_latest()

            if right_xyz is not None:
                thumb_angle = left_thumb_main_joint_angle_deg(right_xyz)
                thumb_value = left_thumb_main_joint_bounded_value(right_xyz, bounds)
                thumb_bend = left_thumb_bend_value(right_xyz, bounds)
                index_angle = finger_fold_angle_deg(left_xyz, right_xyz, Hand.RIGHT, Finger.INDEX)
                index_value = finger_bounded_value(left_xyz, right_xyz, Hand.RIGHT, Finger.INDEX, bounds)

                #if thumb_bend is not None:
                    #hand.set_finger_angle(finger_id=FingerID.THUMB_BEND, angle=thumb_bend)
                if index_value is not None:
                    iv = max(0, min(1000, int(round(index_value))))
                    #hand.set_finger_angle(finger_id=FingerID.INDEX, angle=iv)

                if thumb_bend is not None or index_angle is not None:
                    msg = []
                    if thumb_bend is not None:
                        msg.append(f"thumb bend: {thumb_bend}")
                    if index_angle is not None and index_value is not None:
                        msg.append(f"index: {index_angle:.1f}° -> {int(round(index_value))}")
                    print("  " + "   ".join(msg))
                else:
                    print("Waiting for finger data...", end="\r")
            else:
                print("Waiting for left hand...", end="\r")

            time.sleep(1.0 / 30.0)

    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        receiver.stop()
        #hand.close()


if __name__ == "__main__":
    main()
