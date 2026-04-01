"""
Print left-thumb values from Manus and drive InspireHand THUMB_BEND from tip_x (inverted 0↔1000).
Prints every update. Ctrl+C to exit.
"""

import sys
import time

import numpy as np

from read_manus_hands import (
    THUMB_UP_AXIS,
    ManusSkeletonReceiver,
    left_thumb_main_joint_angle_deg,
    left_thumb_main_joint_bounded_value,
    load_hand_bounds,
    raw_to_bounded_value,
)
from inspire_hand import InspireHand
from inspire_hand.hand import FingerID

# Thumb "out" vs "toward pinky" is encoded in tip X (node4 x - node0 x). Tune these from your p snapshots.
THUMB_TIP_X_LOW = 0.020   # tip x when thumb pointing out → value 0
THUMB_TIP_X_HIGH = 0.028  # tip x when thumb toward pinky → value 1000


# Knuckle (MCP) indices: Index=5, Middle=10, Ring=15 (Layout: Thumb 0-4, Index 5-9, ...)
INDEX_MCP, MIDDLE_MCP, RING_MCP = 5, 10, 15


def palm_plane_normal(left_xyz: np.ndarray) -> np.ndarray:
    """Plane through index, middle, ring knuckles; return unit normal."""
    p = left_xyz[INDEX_MCP]
    q = left_xyz[MIDDLE_MCP]
    r = left_xyz[RING_MCP]
    v1 = q - p
    v2 = r - p
    n = np.cross(v1, v2)
    nn = np.linalg.norm(n)
    return (n / nn) if nn >= 1e-9 else np.zeros(3)


def thumb_direction(left_xyz: np.ndarray) -> np.ndarray:
    """Unit vector from thumb base (node0) to thumb tip (node4)."""
    vec = left_xyz[4] - left_xyz[0]
    nn = np.linalg.norm(vec)
    return (vec / nn) if nn >= 1e-9 else np.zeros(3)


def print_thumb_snapshot(left_xyz: np.ndarray, bounds: dict, hand: InspireHand | None = None) -> None:
    """Print thumb raw and derived values at this moment."""
    n0, n1 = left_xyz[0], left_xyz[1]
    thumb_vec = n1 - n0
    thumb_len = float(np.linalg.norm(thumb_vec))
    thumb_dir_norm = (thumb_vec / thumb_len) if thumb_len >= 1e-9 else np.zeros(3)
    up = THUMB_UP_AXIS / np.linalg.norm(THUMB_UP_AXIS)
    dot_up = float(np.dot(thumb_dir_norm, up))
    angle_deg = left_thumb_main_joint_angle_deg(left_xyz)
    value = left_thumb_main_joint_bounded_value(left_xyz, bounds)

    # Palm plane from knuckles and its normal
    palm_norm = palm_plane_normal(left_xyz)
    thumb_dir = thumb_direction(left_xyz)
    dot_palm_thumb = float(np.dot(palm_norm, thumb_dir))

    # Tip X: out vs toward pinky. Inverted: 0→1000, 1000→0 for THUMB_BEND.
    tip_x = float(left_xyz[4][0] - left_xyz[0][0])
    value_from_tip_x = raw_to_bounded_value(tip_x, THUMB_TIP_X_LOW, THUMB_TIP_X_HIGH)
    iv = max(0, min(1000, 1000 - int(round(value_from_tip_x))))
    print("  value from tip_x 0-1000 (inverted) → THUMB_BEND :", iv)
    if hand is not None:
        hand.set_finger_angle(finger_id=FingerID.THUMB_BEND, angle=iv)
    print()


def main() -> None:
    bounds = load_hand_bounds()
    receiver = ManusSkeletonReceiver(
        address="tcp://localhost:8000",
        left_glove_sn="85ab6e24",
        right_glove_sn="c152afa7",
    )
    hand = InspireHand(port="/dev/ttyUSB0", baudrate=115200, slave_id=1)
    hand.open()

    print("Manus thumb: printing every update. THUMB_BEND from tip_x (0↔1000 inverted). Ctrl+C to quit.\n")
    try:
        while True:
            left_xyz, _ = receiver.get_latest()
            if left_xyz is not None:
                print_thumb_snapshot(left_xyz, bounds, hand=hand)
            else:
                print("No left hand data yet.")
            time.sleep(1.0 / 60.0)
    except KeyboardInterrupt:
        print("\nBye.")
    finally:
        receiver.stop()
        hand.close()


if __name__ == "__main__":
    main()
