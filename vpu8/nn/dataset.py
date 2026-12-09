"""Deterministic 8x8 handwritten digit dataset (0..9) for the H.264 Neural Network Engine."""
from __future__ import annotations

import numpy as np


def _parse_grid(rows: list[str]) -> np.ndarray:
    assert len(rows) == 8, f"Expected 8 rows, got {len(rows)}"
    arr = np.zeros((8, 8), dtype=np.uint8)
    for r, line in enumerate(rows):
        assert len(line) == 8, f"Row {r} length {len(line)} != 8"
        for c, ch in enumerate(line):
            arr[r, c] = 1 if ch != "." else 0
    return arr


# 3 distinct realistic 8x8 handwritten prototypes per digit (0..9):
#   style 0: classic / standard handwritten
#   style 1: narrow / slanted / alternate handwritten
#   style 2: wide / curly / serif handwritten
DIGIT_PROTOTYPES: dict[int, list[tuple[str, np.ndarray]]] = {
    0: [
        ("standard", _parse_grid([
            "..####..",
            ".##..##.",
            ".##..##.",
            ".##..##.",
            ".##..##.",
            ".##..##.",
            ".##..##.",
            "..####..",
        ])),
        ("slanted", _parse_grid([
            "...###..",
            "..#..##.",
            ".##...#.",
            ".#...##.",
            ".#...#..",
            "##..##..",
            ".#..#...",
            "..##....",
        ])),
        ("wide", _parse_grid([
            ".######.",
            "##....##",
            "##....##",
            "##....##",
            "##....##",
            "##....##",
            "##....##",
            ".######.",
        ])),
    ],
    1: [
        ("standard", _parse_grid([
            "...##...",
            "..###...",
            ".####...",
            "...##...",
            "...##...",
            "...##...",
            "...##...",
            ".######.",
        ])),
        ("slanted", _parse_grid([
            "....##..",
            "...###..",
            "....##..",
            "...##...",
            "...##...",
            "..##....",
            "..##....",
            "..##....",
        ])),
        ("plain", _parse_grid([
            "...##...",
            "...##...",
            "...##...",
            "...##...",
            "...##...",
            "...##...",
            "...##...",
            "...##...",
        ])),
    ],
    2: [
        ("standard", _parse_grid([
            ".#####..",
            "##...##.",
            ".....##.",
            "....##..",
            "...##...",
            "..##....",
            ".##.....",
            ".######.",
        ])),
        ("narrow", _parse_grid([
            "..####..",
            ".#...##.",
            ".....##.",
            "....##..",
            "...##...",
            "..##....",
            ".#####..",
            "........",
        ])),
        ("curly", _parse_grid([
            ".#####..",
            "##...##.",
            "#....##.",
            "....##..",
            "..###...",
            ".##.....",
            "##...##.",
            "#######.",
        ])),
    ],
    3: [
        ("standard", _parse_grid([
            ".#####..",
            "##...##.",
            ".....##.",
            "..####..",
            ".....##.",
            ".....##.",
            "##...##.",
            ".#####..",
        ])),
        ("narrow", _parse_grid([
            "..####..",
            ".....##.",
            "....##..",
            "..###...",
            ".....##.",
            ".....##.",
            ".#...##.",
            "..####..",
        ])),
        ("wide", _parse_grid([
            ".######.",
            ".....##.",
            "....##..",
            "..#####.",
            "......##",
            "......##",
            "##...##.",
            ".#####..",
        ])),
    ],
    4: [
        ("open", _parse_grid([
            ".##..##.",
            ".##..##.",
            ".##..##.",
            ".######.",
            ".....##.",
            ".....##.",
            ".....##.",
            ".....##.",
        ])),
        ("closed", _parse_grid([
            "....##..",
            "...###..",
            "..#.##..",
            ".#..##..",
            "#######.",
            "....##..",
            "....##..",
            "....##..",
        ])),
        ("wide", _parse_grid([
            "##...##.",
            "##...##.",
            "##...##.",
            "#######.",
            ".....##.",
            ".....##.",
            ".....##.",
            ".....##.",
        ])),
    ],
    5: [
        ("standard", _parse_grid([
            ".######.",
            ".##.....",
            ".##.....",
            ".#####..",
            ".....##.",
            ".....##.",
            "##...##.",
            ".#####..",
        ])),
        ("boxy", _parse_grid([
            ".######.",
            ".##.....",
            ".#####..",
            ".....##.",
            ".....##.",
            ".....##.",
            ".##..##.",
            "..####..",
        ])),
        ("slanted", _parse_grid([
            "..#####.",
            "..#.....",
            ".#####..",
            ".....##.",
            ".....##.",
            "....##..",
            ".#..##..",
            "..###...",
        ])),
    ],
    6: [
        ("standard", _parse_grid([
            "..####..",
            ".##.....",
            "##......",
            "######..",
            "##...##.",
            "##...##.",
            "##...##.",
            ".#####..",
        ])),
        ("tall", _parse_grid([
            "...###..",
            "..##....",
            ".##.....",
            ".#####..",
            ".##..##.",
            ".##..##.",
            ".##..##.",
            "..####..",
        ])),
        ("curly", _parse_grid([
            "..#####.",
            ".##...#.",
            "##......",
            "######..",
            "##...##.",
            "##...##.",
            ".##..##.",
            "..####..",
        ])),
    ],
    7: [
        ("standard", _parse_grid([
            ".######.",
            ".....##.",
            "....##..",
            "...##...",
            "..##....",
            "..##....",
            "..##....",
            "..##....",
        ])),
        ("crossed", _parse_grid([
            ".######.",
            ".....##.",
            "....##..",
            "..#####.",
            "...##...",
            "..##....",
            "..##....",
            "..##....",
        ])),
        ("hooked", _parse_grid([
            "#######.",
            "##...##.",
            ".....##.",
            "....##..",
            "...##...",
            "...##...",
            "..##....",
            "..##....",
        ])),
    ],
    8: [
        ("standard", _parse_grid([
            "..####..",
            ".##..##.",
            ".##..##.",
            "..####..",
            ".##..##.",
            ".##..##.",
            ".##..##.",
            "..####..",
        ])),
        ("wide", _parse_grid([
            ".#####..",
            "##...##.",
            "##...##.",
            ".#####..",
            "##...##.",
            "##...##.",
            "##...##.",
            ".#####..",
        ])),
        ("snowman", _parse_grid([
            "..####..",
            ".#...#..",
            "..####..",
            ".##..##.",
            "##....##",
            "##....##",
            ".##..##.",
            "..####..",
        ])),
    ],
    9: [
        ("standard", _parse_grid([
            ".#####..",
            "##...##.",
            "##...##.",
            ".######.",
            ".....##.",
            ".....##.",
            "....##..",
            "..###...",
        ])),
        ("straight", _parse_grid([
            "..####..",
            ".##..##.",
            ".##..##.",
            "..#####.",
            ".....##.",
            ".....##.",
            ".....##.",
            ".....##.",
        ])),
        ("curly", _parse_grid([
            ".#####..",
            "##...##.",
            "##...##.",
            ".######.",
            ".....##.",
            ".....##.",
            "##...##.",
            ".#####..",
        ])),
    ],
}


def shift_bitmap(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Shift an 8x8 bitmap by (dx, dy) with zero padding."""
    out = np.zeros_like(img)
    h, w = img.shape
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)
    if src_y0 < src_y1 and src_x0 < src_x1:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = img[src_y0:src_y1, src_x0:src_x1]
    return out


def augment_digit(
    base: np.ndarray,
    rng: np.random.Generator,
    max_shift: int = 1,
    stroke_prob: float = 0.55,
    noise_flips: int = 2,
) -> np.ndarray:
    """Apply realistic shift, stroke thickness jitter, and salt-and-pepper noise."""
    img = base.copy()

    # 1. Small shift that keeps almost all ink inside the 8x8 frame
    if max_shift > 0 and rng.random() < 0.7:
        valid_shifts = [(0, 0)]
        base_mass = int(img.sum())
        for dy in range(-max_shift, max_shift + 1):
            for dx in range(-max_shift, max_shift + 1):
                if dx == 0 and dy == 0:
                    continue
                cand = shift_bitmap(img, dx, dy)
                if int(cand.sum()) >= base_mass - 2:
                    valid_shifts.append((dx, dy))
        dx, dy = valid_shifts[int(rng.integers(0, len(valid_shifts)))]
        img = shift_bitmap(img, dx, dy)

    # 2. Local stroke thickness variation (add/remove 1..2 pixels along stroke edges)
    if rng.random() < stroke_prob:
        padded = np.pad(img, 1, mode="constant", constant_values=0)
        nbr4 = padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
        if rng.random() < 0.5:
            # Slight thinning: drop 1..2 ink pixels that have >= 2 cardinal ink neighbors
            cands = np.argwhere((img == 1) & (nbr4 >= 2))
            if len(cands) > 0:
                k = int(rng.integers(1, min(3, len(cands)) + 1))
                chosen = rng.choice(len(cands), size=k, replace=False)
                for idx in chosen:
                    r, c = cands[idx]
                    img[r, c] = 0
        else:
            # Slight thickening: add 1..2 background pixels adjacent to >= 2 ink neighbors
            cands = np.argwhere((img == 0) & (nbr4 >= 2))
            if len(cands) > 0:
                k = int(rng.integers(1, min(3, len(cands)) + 1))
                chosen = rng.choice(len(cands), size=k, replace=False)
                for idx in chosen:
                    r, c = cands[idx]
                    img[r, c] = 1

    # 3. Salt-and-pepper bit flips (0..noise_flips random pixels)
    if noise_flips > 0:
        n_flips = int(rng.integers(0, noise_flips + 1))
        if n_flips > 0:
            coords = rng.choice(64, size=n_flips, replace=False)
            flat = img.reshape(-1)
            flat[coords] ^= 1

    return img


def make_dataset(
    seed: int = 42,
    n_train_per_class: int = 240,
    n_test_per_class: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic train and held-out test sets of 8x8 handwritten digits.

    Returns (X_train, y_train, X_test, y_test) with X shape (N, 8, 8) uint8 in {0, 1}
    and y shape (N,) int64 in 0..9.
    """
    rng_train = np.random.default_rng(seed)
    rng_test = np.random.default_rng(seed + 10007)

    x_tr, y_tr = [], []
    x_te, y_te = [], []

    for digit in range(10):
        protos = [p for _, p in DIGIT_PROTOTYPES[digit]]
        # Include clean prototypes in training set too
        for p in protos:
            x_tr.append(p.copy())
            y_tr.append(digit)
        for _ in range(n_train_per_class - len(protos)):
            base = protos[int(rng_train.integers(0, len(protos)))]
            x_tr.append(augment_digit(base, rng_train, max_shift=1, stroke_prob=0.6, noise_flips=2))
            y_tr.append(digit)
        for _ in range(n_test_per_class):
            base = protos[int(rng_test.integers(0, len(protos)))]
            x_te.append(augment_digit(base, rng_test, max_shift=1, stroke_prob=0.6, noise_flips=2))
            y_te.append(digit)

    X_train = np.stack(x_tr, axis=0).astype(np.uint8)
    y_train = np.array(y_tr, dtype=np.int64)
    X_test = np.stack(x_te, axis=0).astype(np.uint8)
    y_test = np.array(y_te, dtype=np.int64)

    # Deterministically shuffle both sets
    perm_tr = rng_train.permutation(len(y_train))
    perm_te = rng_test.permutation(len(y_test))
    return X_train[perm_tr], y_train[perm_tr], X_test[perm_te], y_test[perm_te]


def _build_showcase_digits() -> list[tuple[int, str, np.ndarray]]:
    """Build 20 curated, recognizable 8x8 test digits (clean + noisy/handwritten 0..9)."""
    rng = np.random.default_rng(2026)
    bank: list[tuple[int, str, np.ndarray]] = []
    # First 10: clean classic / alternate digits 0..9
    for d in range(10):
        style_name, proto = DIGIT_PROTOTYPES[d][0]
        bank.append((d, f"digit_{d}_{style_name}", proto.copy()))
    # Next 10: shifted / noisy / alternate handwritten digits 0..9
    for d in range(10):
        alt_idx = 1 if (d % 2 == 0) else 2
        style_name, proto = DIGIT_PROTOTYPES[d][alt_idx]
        noisy = augment_digit(proto, rng, max_shift=1, stroke_prob=0.5, noise_flips=1)
        bank.append((d, f"digit_{d}_{style_name}_noisy", noisy))
    return bank


SHOWCASE_DIGITS: list[tuple[int, str, np.ndarray]] = _build_showcase_digits()


def format_digit_ascii(img: np.ndarray) -> str:
    """Format an 8x8 binary digit as ASCII art for terminal inspection."""
    return "\n".join("".join("#" if px else "." for px in row) for row in img)
