"""
Continuous Action Codec & 8x Dihedral Symmetry Augmentation for TH19 Super Bowler + QC + Recall.
Pure NumPy/Math (works identically on Termux, Colab Pro, and PyTorch GPU).

Physical Action Space (5 params matching coc_th19_sim_v3 rl_env.evaluate_plan):
  - qc_angle_deg:      [0, 360)   encoded as (sin, cos) -> eliminates 359° <-> 0° discontinuity!
  - push_angle_deg:    [0, 360)   encoded as (sin, cos)
  - funnel_offset_rad: [0.30, 0.90]
  - recall_t:          [18.0, 40.0] sec
  - tome_t:            [32.0, 62.0] sec
Neural Action Vector: 7 floats -> [sin_qc, cos_qc, sin_push, cos_push, z_funnel, z_recall, z_tome]
"""
import math
from typing import Dict, Tuple, List
import numpy as np

DIFFICULTY_LIST = ["no_modifiers", "legend_3", "legend_2", "legend_1", "esports"]


def difficulty_to_onehot(diff: str) -> np.ndarray:
    vec = np.zeros(len(DIFFICULTY_LIST), dtype=np.float32)
    idx = DIFFICULTY_LIST.index(diff) if diff in DIFFICULTY_LIST else 0
    vec[idx] = 1.0
    return vec


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(x)))))


def _logit(p: float) -> float:
    p = max(1e-4, min(1.0 - 1e-4, float(p)))
    return math.log(p / (1.0 - p))


def encode_action(
    qc_angle_deg: float,
    push_angle_deg: float,
    funnel_offset_rad: float = 0.55,
    recall_t: float = 30.0,
    tome_t: float = 43.0,
) -> np.ndarray:
    qr = math.radians(qc_angle_deg)
    pr = math.radians(push_angle_deg)
    nf = (funnel_offset_rad - 0.30) / (0.90 - 0.30)
    nr = (recall_t - 18.0) / (40.0 - 18.0)
    nt = (tome_t - 32.0) / (62.0 - 32.0)
    return np.array([
        math.sin(qr), math.cos(qr),
        math.sin(pr), math.cos(pr),
        _logit(nf), _logit(nr), _logit(nt),
    ], dtype=np.float32)


def decode_action(raw7: np.ndarray) -> Dict[str, float]:
    s_qc, c_qc, s_p, c_p, z_f, z_r, z_t = [float(x) for x in raw7]
    qc_deg = (math.degrees(math.atan2(s_qc, c_qc)) + 360.0) % 360.0
    push_deg = (math.degrees(math.atan2(s_p, c_p)) + 360.0) % 360.0
    funnel = 0.30 + _sigmoid(z_f) * (0.90 - 0.30)
    recall = 18.0 + _sigmoid(z_r) * (40.0 - 18.0)
    tome = 32.0 + _sigmoid(z_t) * (62.0 - 32.0)
    # Enforce physical ordering: Warden Tome/Torch must fire after Recall redeploy!
    if tome < recall + 5.0:
        tome = min(62.0, recall + 5.0)
    return {
        "qc_angle_deg": round(qc_deg, 1),
        "push_angle_deg": round(push_deg, 1),
        "funnel_offset_rad": round(funnel, 3),
        "recall_t": round(recall, 1),
        "tome_t": round(tome, 1),
    }


def augment_dihedral_8x(
    grid_10x44x44: np.ndarray,
    qc_angle_deg: float,
    push_angle_deg: float,
) -> List[Tuple[np.ndarray, float, float]]:
    """
    Multiply 30 pro replays into 240 exact training examples via D4 symmetry (4 rotations x 2 flips).
    In image coords (x right, y down), k=1 np.rot90 CCW rotates vectors by -90 deg in (x, y) angle space.
    """
    augmented = []
    for flip in (False, True):
        g_base = np.flip(grid_10x44x44, axis=2).copy() if flip else grid_10x44x44.copy()
        a_qc = (180.0 - qc_angle_deg) % 360.0 if flip else qc_angle_deg
        a_push = (180.0 - push_angle_deg) % 360.0 if flip else push_angle_deg
        for k in range(4):
            g_rot = np.rot90(g_base, k=k, axes=(1, 2)).copy()
            r_qc = (a_qc - 90.0 * k) % 360.0
            r_push = (a_push - 90.0 * k) % 360.0
            augmented.append((g_rot, r_qc, r_push))
    return augmented
