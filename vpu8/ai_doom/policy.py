"""Trained 2-layer recurrent binary-threshold Neural Network policy for H264-AI-DOOM.

Architecture (pure integer ternary weights {-1, 0, +1} + integer biases):
  - Inputs (17 bits):
      16 vision features extracted directly from DOOM's 24 H.264 raycast columns
      (`out_dist[0..23]`, `out_mat[0..23]`):
        - near[0..5]:       out_dist[c] <= 3 for c in (2, 6, 10, 13, 17, 21)
        - open[0..5]:       out_dist[c] >= 7 for c in (2, 6, 10, 13, 17, 21)
        - center_blocked:   any(out_dist[c] <= 4 for c in (10, 11, 12, 13))
        - right_more_open:  out_dist[17] > out_dist[6]
        - portal_seen:      any(out_mat[c] == 3 for c in (10, 11, 12, 13))
        - tech_seen:        any(out_mat[c] == 2 for c in (11, 12))
      + 1 recurrent turn-memory bit:
        - ai_mem:           0 = last turned left, 1 = last turned right
  - Hidden Layer (8 threshold neurons):
      h[j] = 1 iff (sum_i W1[j, i] * x[i] + b1[j]) >= 0,  j = 0..7
  - Output Layer (4 action neurons: [FWD, LEFT, RIGHT, FIRE]):
      a[k] = 1 iff (sum_j W2[k, j] * h[j] + b2[k]) >= 0,  k = 0..3

Trained in pure NumPy using Straight-Through Estimator (STE) + Adam + L1 sparsity +
exact ternary coordinate polish across 8,352 navigable pose-memory states in `DUNGEON_MAP`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from vpu8.doom.map import (
    DEFAULT_NUM_COLS,
    DUNGEON_MAP,
    RAY_DX_24,
    RAY_DY_24,
    _sext_to_7,
    doom_step_ref,
    is_wall,
    make_initial_state,
    map_cell,
    unpack_doom_frame,
)

# 6 spatial sectors (4 columns each: FL=0..3, ML=4..7, CL=8..11, CR=12..15, MR=16..19, FR=20..23)
SECT_COLS: tuple[int, ...] = (2, 6, 10, 13, 17, 21)
CENTER_COLS: tuple[int, ...] = (10, 11, 12, 13)
TECH_COLS: tuple[int, ...] = (11, 12)

FEATURE_NAMES: tuple[str, ...] = (
    "near_fl",
    "near_ml",
    "near_cl",
    "near_cr",
    "near_mr",
    "near_fr",
    "open_fl",
    "open_ml",
    "open_cl",
    "open_cr",
    "open_mr",
    "open_fr",
    "center_blocked",
    "right_more_open",
    "portal_seen",
    "tech_seen",
    "ai_mem",
)

ACTION_NAMES: tuple[str, ...] = ("FWD", "LEFT", "RIGHT", "FIRE")

# Deterministic trained ternary weights from `train_policy(seed=46)`:
#   - Dataset: 8,352 samples (4,176 navigable poses x 2 memory states)
#   - Accuracy: 98.69% per-action bit accuracy, 95.23% exact 4-action match
#   - Sparsity: Layer 1 fan-in [5,4,5,4,3,2,2,5] (30 synapses), Layer 2 [4,4,4,4] (16 synapses)
#   - Closed-loop rollout: 5 tiles in 30f, 10 tiles in 60f, 25/26 tiles in 300f, all 4 actions!
TRAINED_W1: tuple[tuple[int, ...], ...] = (
    (0, 1, 0, 0, 0, -1, -1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1),
    (0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, -1, 0, 1, 1, 0),
    (-1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1),
    (0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, -1, 0, -1, -1, 0),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1),
    (0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0),
    (-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0),
    (-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 1, 1, -1),
)
TRAINED_B1: tuple[int, ...] = (-1, 0, 0, 1, -2, -1, 0, 0)

TRAINED_W2: tuple[tuple[int, ...], ...] = (
    (0, 1, 0, 1, 0, -1, 1, 0),
    (-1, -1, 0, 0, 0, 1, 0, 1),
    (1, -1, -1, 0, 0, 0, -1, 0),
    (0, 1, 0, -1, 1, 1, 0, 0),
)
TRAINED_B2: tuple[int, ...] = (-1, -1, 0, -1)

TRAINED_BIT_ACC = 0.9869492337164751
TRAINED_EXACT_ACC = 0.9523467432950191
TRAINED_DATASET_SIZE = 8352


@dataclass(frozen=True)
class TrainedPolicy:
    """Trained 2-layer ternary-weight binary-threshold neural network policy."""

    W1: tuple[tuple[int, ...], ...]  # shape (8, 17), entries in {-1, 0, +1}
    b1: tuple[int, ...]              # shape (8,)
    W2: tuple[tuple[int, ...], ...]  # shape (4, 8), entries in {-1, 0, +1}
    b2: tuple[int, ...]              # shape (4,)
    train_bit_acc: float = TRAINED_BIT_ACC
    train_exact_acc: float = TRAINED_EXACT_ACC
    dataset_size: int = TRAINED_DATASET_SIZE

    def layer1(self, features: list[int] | tuple[int, ...]) -> list[int]:
        """Compute 8 binary hidden neuron activations from 17 binary inputs."""
        h: list[int] = []
        for row, bias in zip(self.W1, self.b1):
            acc = bias
            for w, x in zip(row, features):
                if w == 1:
                    acc += x
                elif w == -1:
                    acc -= x
            h.append(1 if acc >= 0 else 0)
        return h

    def layer2(self, hidden: list[int] | tuple[int, ...]) -> list[int]:
        """Compute 4 binary action outputs [FWD, LEFT, RIGHT, FIRE] from 8 hidden bits."""
        acts: list[int] = []
        for row, bias in zip(self.W2, self.b2):
            acc = bias
            for w, h_bit in zip(row, hidden):
                if w == 1:
                    acc += h_bit
                elif w == -1:
                    acc -= h_bit
            acts.append(1 if acc >= 0 else 0)
        return acts

    def forward(self, features: list[int] | tuple[int, ...]) -> tuple[list[int], list[int]]:
        """Run both layers and return `(hidden_bits[8], action_bits[4])`."""
        h = self.layer1(features)
        return h, self.layer2(h)


def get_trained_policy() -> TrainedPolicy:
    """Return the saved deterministic trained 2-layer ternary neural network policy."""
    return TrainedPolicy(
        W1=TRAINED_W1,
        b1=TRAINED_B1,
        W2=TRAINED_W2,
        b2=TRAINED_B2,
        train_bit_acc=TRAINED_BIT_ACC,
        train_exact_acc=TRAINED_EXACT_ACC,
        dataset_size=TRAINED_DATASET_SIZE,
    )


def extract_vision_features(
    out_dist: list[int],
    out_mat: list[int],
    ai_mem: int,
) -> list[int]:
    """Extract 16 binary vision features + 1 recurrent memory bit from DOOM's 24 columns."""
    feats: list[int] = []
    # 0..5: near[s] = (dist[c] <= 3)
    for c in SECT_COLS:
        feats.append(1 if out_dist[c] <= 3 else 0)
    # 6..11: open[s] = (dist[c] >= 7)
    for c in SECT_COLS:
        feats.append(1 if out_dist[c] >= 7 else 0)
    # 12: center_blocked = any(dist[10..13] <= 4)
    feats.append(1 if any(out_dist[c] <= 4 for c in CENTER_COLS) else 0)
    # 13: right_more_open = (dist[17] > dist[6])
    feats.append(1 if out_dist[17] > out_dist[6] else 0)
    # 14: portal_seen = any(mat[10..13] == 3)
    feats.append(1 if any(out_mat[c] == 3 for c in CENTER_COLS) else 0)
    # 15: tech_seen = any(mat[11..12] == 2)
    feats.append(1 if any(out_mat[c] == 2 for c in TECH_COLS) else 0)
    # 16: recurrent turn-memory neuron
    feats.append(1 if ai_mem else 0)
    return feats


def expert_policy(features: list[int]) -> list[int]:
    """Expert navigation + targeting teacher on the 17 binary input features."""
    near = features[0:6]
    opn = features[6:12]
    center_blocked = features[12]
    right_more_open = features[13]
    portal_seen = features[14]
    tech_seen = features[15]
    ai_mem = features[16]

    fire = 1 if (portal_seen or tech_seen) else 0
    if center_blocked:
        fwd = 0
        # Choose turn direction toward the more open side, with ai_mem hysteresis
        score = (
            (1 if right_more_open else -1)
            + opn[4] + opn[5] - opn[0] - opn[1]
            + near[0] + near[1] - near[4] - near[5]
            + (2 if ai_mem else -2)
        )
        if score >= 0:
            left, right = 0, 1
        else:
            left, right = 1, 0
    else:
        fwd = 1
        left_wall = (near[0] or near[1]) and not (near[4] or near[5])
        right_wall = (near[4] or near[5]) and not (near[0] or near[1])
        if left_wall:
            left, right = 0, 1
        elif right_wall:
            left, right = 1, 0
        else:
            left, right = 0, 0
    return [fwd, left, right, fire]


def _raycast_pose_exact(px: int, py: int, ang: int) -> tuple[list[int], list[int]]:
    """Exact 24-column raycast matching `doom_step_ref` for dataset generation."""
    ang_lut = ang & 0x3E
    rx = [px] * DEFAULT_NUM_COLS
    ry = [py] * DEFAULT_NUM_COLS
    dist = [15] * DEFAULT_NUM_COLS
    mat = [0] * DEFAULT_NUM_COLS
    for step in range(1, 16):
        for c in range(DEFAULT_NUM_COLS):
            tx = rx[c] >> 4
            ty = ry[c] >> 4
            m = map_cell(tx, ty)
            if mat[c] == 0 and m != 0:
                dist[c] = step
                mat[c] = m
            dx7 = _sext_to_7(RAY_DX_24[c][ang_lut], 4)
            dy7 = _sext_to_7(RAY_DY_24[c][ang_lut], 4)
            rx[c] = (rx[c] + dx7) & 0x7F
            ry[c] = (ry[c] + dy7) & 0x7F
    return dist, mat


def build_navigation_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Generate 8,352 labeled (features[17], actions[4]) pairs across 4,176 navigable poses."""
    x_list: list[list[int]] = []
    y_list: list[list[int]] = []
    for ty in range(1, 7):
        for tx in range(1, 7):
            if DUNGEON_MAP[ty][tx] != 0:
                continue
            for oy in (4, 8, 12):
                for ox in (4, 8, 12):
                    px = tx * 16 + ox
                    py = ty * 16 + oy
                    for ang in range(0, 64, 4):
                        dist, mat = _raycast_pose_exact(px, py, ang)
                        for ai_mem in (0, 1):
                            feats = extract_vision_features(dist, mat, ai_mem)
                            x_list.append(feats)
                            y_list.append(expert_policy(feats))
    return np.array(x_list, dtype=np.int32), np.array(y_list, dtype=np.int32)


def _quant_ternary(w: np.ndarray, thr: float = 0.35) -> np.ndarray:
    q = np.zeros_like(w)
    q[w > thr] = 1.0
    q[w < -thr] = -1.0
    return q


def _eval_int_nn(
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    xi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    h = (xi @ w1.T + b1 >= 0).astype(np.int32)
    o = (h @ w2.T + b2 >= 0).astype(np.int32)
    return h, o


def _coordinate_polish(
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    xi: np.ndarray,
    yi: np.ndarray,
    l1_pen: float = 0.0005,
    max_fanin1: int = 7,
    max_fanin2: int = 6,
    max_iters: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact discrete ternary coordinate descent polishing accuracy and sparsity."""
    w1 = w1.copy()
    b1 = b1.copy()
    w2 = w2.copy()
    b2 = b2.copy()
    n_samples = len(xi)

    def objective(cw1: np.ndarray, cb1: np.ndarray, cw2: np.ndarray, cb2: np.ndarray) -> float:
        _, o = _eval_int_nn(cw1, cb1, cw2, cb2, xi)
        err = float(np.sum(o != yi)) / (n_samples * 4.0)
        nnz = int(np.count_nonzero(cw1)) + int(np.count_nonzero(cw2))
        return err + l1_pen * nnz

    cur = objective(w1, b1, w2, b2)
    for _ in range(max_iters):
        improved = False
        for k in range(4):
            for j in range(8):
                orig = int(w2[k, j])
                best_val = orig
                best_s = cur
                for cand in (-1, 0, 1):
                    if cand == orig:
                        continue
                    if cand != 0 and orig == 0 and int(np.count_nonzero(w2[k])) >= max_fanin2:
                        continue
                    w2[k, j] = cand
                    s = objective(w1, b1, w2, b2)
                    if s < best_s - 1e-9:
                        best_s = s
                        best_val = cand
                w2[k, j] = best_val
                if best_val != orig:
                    cur = best_s
                    improved = True
            orig_b = int(b2[k])
            best_b = orig_b
            best_s = cur
            for cand_b in range(-6, 7):
                if cand_b == orig_b:
                    continue
                b2[k] = cand_b
                s = objective(w1, b1, w2, b2)
                if s < best_s - 1e-9:
                    best_s = s
                    best_b = cand_b
            b2[k] = best_b
            if best_b != orig_b:
                cur = best_s
                improved = True

        for h_i in range(8):
            for f_i in range(17):
                orig = int(w1[h_i, f_i])
                best_val = orig
                best_s = cur
                for cand in (-1, 0, 1):
                    if cand == orig:
                        continue
                    if cand != 0 and orig == 0 and int(np.count_nonzero(w1[h_i])) >= max_fanin1:
                        continue
                    w1[h_i, f_i] = cand
                    s = objective(w1, b1, w2, b2)
                    if s < best_s - 1e-9:
                        best_s = s
                        best_val = cand
                w1[h_i, f_i] = best_val
                if best_val != orig:
                    cur = best_s
                    improved = True
            orig_b = int(b1[h_i])
            best_b = orig_b
            best_s = cur
            for cand_b in range(-6, 7):
                if cand_b == orig_b:
                    continue
                b1[h_i] = cand_b
                s = objective(w1, b1, w2, b2)
                if s < best_s - 1e-9:
                    best_s = s
                    best_b = cand_b
            b1[h_i] = best_b
            if best_b != orig_b:
                cur = best_s
                improved = True

        if not improved:
            break
    return w1, b1, w2, b2


def train_policy(
    seed: int = 46,
    epochs: int = 300,
    lr: float = 0.04,
    l1_reg: float = 0.005,
    max_fanin1: int = 7,
    max_fanin2: int = 6,
) -> TrainedPolicy:
    """Train the 2-layer ternary-weight DOOM neural network in pure NumPy (STE + Adam + polish)."""
    xi, yi = build_navigation_dataset()
    xf = xi.astype(np.float32)
    yf = yi.astype(np.float32)
    n_samples = len(xf)

    rng = np.random.default_rng(seed)
    w1 = rng.normal(0.0, 0.5, (8, 17)).astype(np.float32)
    b1 = rng.normal(0.0, 0.5, (8,)).astype(np.float32)
    w2 = rng.normal(0.0, 0.5, (4, 8)).astype(np.float32)
    b2 = rng.normal(0.0, 0.5, (4,)).astype(np.float32)

    params = [w1, b1, w2, b2]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]

    for epoch in range(1, epochs + 1):
        temp = max(0.2, 1.0 * (0.985 ** epoch))
        w1q = _quant_ternary(w1, 0.35)
        w2q = _quant_ternary(w2, 0.35)
        b1q = np.round(b1)
        b2q = np.round(b2)

        # Half-integer +0.5 shift aligns continuous sigmoid(z+0.5) with integer step (z >= 0)
        z1 = xf @ w1q.T + b1q + 0.5
        h_hard = (z1 > 0).astype(np.float32)
        sig1 = 1.0 / (1.0 + np.exp(-np.clip(z1 / temp, -15.0, 15.0)))
        h = h_hard if epoch > 80 else sig1

        z2 = h @ w2q.T + b2q + 0.5
        p2 = 1.0 / (1.0 + np.exp(-np.clip(z2 / temp, -15.0, 15.0)))

        dz2 = (p2 - yf) / (n_samples * temp)
        dw2 = dz2.T @ h + l1_reg * np.sign(w2)
        db2 = dz2.sum(axis=0)

        dh = dz2 @ w2q
        dz1 = dh * sig1 * (1.0 - sig1) / temp
        dw1 = dz1.T @ xf + l1_reg * np.sign(w1)
        db1 = dz1.sum(axis=0)

        for i, g in enumerate((dw1, db1, dw2, db2)):
            m_adam[i] = 0.9 * m_adam[i] + 0.1 * g
            v_adam[i] = 0.999 * v_adam[i] + 0.001 * (g ** 2)
            mh = m_adam[i] / (1.0 - 0.9 ** epoch)
            vh = v_adam[i] / (1.0 - 0.999 ** epoch)
            params[i] -= lr * mh / (np.sqrt(vh) + 1e-8)
            if i in (0, 2):
                np.clip(params[i], -1.5, 1.5, out=params[i])

    w1i = _quant_ternary(w1, 0.35).astype(np.int32)
    b1i = np.round(b1).astype(np.int32)
    w2i = _quant_ternary(w2, 0.35).astype(np.int32)
    b2i = np.round(b2).astype(np.int32)

    for j in range(8):
        if int(np.count_nonzero(w1i[j])) > max_fanin1:
            drop = np.argsort(-np.abs(w1[j]))[max_fanin1:]
            w1i[j, drop] = 0
    for k in range(4):
        if int(np.count_nonzero(w2i[k])) > max_fanin2:
            drop = np.argsort(-np.abs(w2[k]))[max_fanin2:]
            w2i[k, drop] = 0

    w1i, b1i, w2i, b2i = _coordinate_polish(
        w1i, b1i, w2i, b2i, xi, yi, max_fanin1=max_fanin1, max_fanin2=max_fanin2
    )
    _, preds = _eval_int_nn(w1i, b1i, w2i, b2i, xi)
    bit_acc = float((preds == yi).mean())
    exact_acc = float((preds == yi).all(axis=1).mean())

    return TrainedPolicy(
        W1=tuple(tuple(int(v) for v in row) for row in w1i),
        b1=tuple(int(v) for v in b1i),
        W2=tuple(tuple(int(v) for v in row) for row in w2i),
        b2=tuple(int(v) for v in b2i),
        train_bit_acc=bit_acc,
        train_exact_acc=exact_acc,
        dataset_size=n_samples,
    )


def simulate_policy_closed_loop(
    policy: TrainedPolicy | None = None,
    n_frames: int = 60,
) -> dict[str, Any]:
    """Run exact 2-stage pipelined closed-loop 3D simulation matching the H.264 hardware bit-for-bit."""
    pol = policy if policy is not None else get_trained_policy()
    st = make_initial_state(DEFAULT_NUM_COLS)
    ai_h = [0] * 8
    ai_act = [0, 0, 0, 0]
    ai_mem = 0

    tiles: set[tuple[int, int]] = set()
    action_counts = [0, 0, 0, 0]
    hidden_counts = [0] * 8
    trajectory: list[dict[str, Any]] = []
    wall_clips = 0

    for frame_idx in range(n_frames):
        inp = {
            "in_fwd": ai_act[0],
            "in_left": ai_act[1],
            "in_right": ai_act[2],
            "in_fire": ai_act[3],
        }
        next_h = ai_h
        next_act = ai_act
        for s in range(16):
            if s == 14:
                fr_prev = unpack_doom_frame(st, DEFAULT_NUM_COLS)
                feats = extract_vision_features(fr_prev["dist"], fr_prev["mat"], ai_mem)
                next_h = pol.layer1(feats)
            if s == 15:
                next_act = pol.layer2(ai_h)
            st = doom_step_ref(st, inp, DEFAULT_NUM_COLS)
            if s == 14:
                ai_h = next_h
            if s == 15:
                ai_act = next_act
                if ai_act[2] and not ai_act[1]:
                    ai_mem = 1
                elif ai_act[1] and not ai_act[2]:
                    ai_mem = 0

        fr = unpack_doom_frame(st, DEFAULT_NUM_COLS)
        tx, ty = fr["px"] >> 4, fr["py"] >> 4
        if is_wall(tx, ty) != 0:
            wall_clips += 1
        tiles.add((tx, ty))
        for k in range(4):
            action_counts[k] += ai_act[k]
        for j in range(8):
            hidden_counts[j] += ai_h[j]
        trajectory.append(
            {
                "frame": frame_idx + 1,
                "px": fr["px"],
                "py": fr["py"],
                "ang": fr["ang"],
                "tile": (tx, ty),
                "fire_anim": fr["fire_anim"],
                "ai_h": list(ai_h),
                "ai_act": list(ai_act),
                "ai_mem": ai_mem,
                "dist": fr["dist"],
                "mat": fr["mat"],
                "shade": fr["shade"],
            }
        )

    return {
        "n_frames": n_frames,
        "tiles": sorted(tiles),
        "num_tiles": len(tiles),
        "action_counts": {name: action_counts[i] for i, name in enumerate(ACTION_NAMES)},
        "hidden_counts": hidden_counts,
        "wall_clips": wall_clips,
        "trajectory": trajectory,
    }


if __name__ == "__main__":
    trained = train_policy(seed=46)
    saved = get_trained_policy()
    assert trained.W1 == saved.W1 and trained.b1 == saved.b1
    assert trained.W2 == saved.W2 and trained.b2 == saved.b2
    sim = simulate_policy_closed_loop(saved, n_frames=60)
    print(
        f"Trained 2-layer ternary NN (17->8->4): "
        f"bit_acc={trained.train_bit_acc * 100:.2f}%, exact_acc={trained.train_exact_acc * 100:.2f}% "
        f"({trained.dataset_size} samples)"
    )
    print(
        f"60-frame closed-loop simulation: {sim['num_tiles']} distinct tiles {sim['tiles']}, "
        f"actions={sim['action_counts']}, wall_clips={sim['wall_clips']}"
    )
    assert sim["num_tiles"] >= 4
    assert sim["action_counts"]["FWD"] > 0
    assert sim["action_counts"]["LEFT"] > 0 and sim["action_counts"]["RIGHT"] > 0
    assert sim["action_counts"]["FIRE"] > 0
    assert sim["wall_clips"] == 0
    print("[PASS] Trained neural network policy verified!")
