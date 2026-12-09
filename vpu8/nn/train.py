"""Quantization-aware training (STE + Adam) for a ternary-weight 64->16->10 MLP.

All weights are strictly ternary in {-1, 0, +1} with integer biases and exact
fan-in / saturation budgets so that every intermediate sum in H.264 8-bit
weighted prediction stays strictly in [0, 255] with zero overflow across all
2^64 possible binary 8x8 inputs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dataset import SHOWCASE_DIGITS, make_dataset


@dataclass(frozen=True)
class QuantizedMLP:
    """Exact integer 2-layer MLP (64 -> 16 ReLU -> 10) compiled to H.264."""

    W1: np.ndarray        # (16, 64) int8 in {-1, 0, +1}
    b1: np.ndarray        # (16,) int32
    W2: np.ndarray        # (10, 16) int8 in {-1, 0, +1}
    b2: np.ndarray        # (10,) int32
    input_scale: int = 8
    hidden_shift: int = 3
    logit_offset: int = 120

    def verify_non_saturation(self) -> dict[str, int]:
        """Mathematically prove zero 8-bit saturation across ALL 2^64 possible 8x8 binary inputs."""
        assert self.W1.shape == (16, 64)
        assert self.b1.shape == (16,)
        assert self.W2.shape == (10, 16)
        assert self.b2.shape == (10,)
        assert set(np.unique(self.W1).tolist()).issubset({-1, 0, 1})
        assert set(np.unique(self.W2).tolist()).issubset({-1, 0, 1})
        assert 0 <= self.logit_offset <= 127

        pos1 = (self.W1 == 1).sum(axis=1)
        neg1 = (self.W1 == -1).sum(axis=1)
        b1_pos = np.maximum(0, self.b1)
        b1_neg = np.maximum(0, -self.b1)

        p1_worst = int((pos1 * self.input_scale + b1_pos).max())
        n1_worst = int((neg1 * self.input_scale + b1_neg).max())
        if p1_worst > 255 or n1_worst > 255:
            raise ValueError(f"Layer 1 worst-case overflow: P1_max={p1_worst}, N1_max={n1_worst}")

        h_raw_worst = p1_worst
        if self.hidden_shift >= 1:
            h_worst = (h_raw_worst + (1 << (self.hidden_shift - 1))) >> self.hidden_shift
        else:
            h_worst = h_raw_worst

        pos2 = (self.W2 == 1).sum(axis=1)
        neg2 = (self.W2 == -1).sum(axis=1)
        b2_pos = np.maximum(0, self.b2)
        b2_neg = np.maximum(0, -self.b2)

        p2_worst = int((pos2 * h_worst + b2_pos).max())
        n2_worst = int((neg2 * h_worst + b2_neg).max())
        if p2_worst > 255 or n2_worst > 255:
            raise ValueError(f"Layer 2 worst-case overflow: P2_max={p2_worst}, N2_max={n2_worst}")

        terms1_max = int(
            max(
                (pos1 + (b1_pos > 0)).max(),
                (neg1 + (b1_neg > 0)).max(),
            )
        )
        terms2_max = int(
            max(
                (pos2 + (b2_pos > 0)).max(),
                (neg2 + (b2_neg > 0)).max(),
            )
        )
        return {
            "p1_worst": p1_worst,
            "n1_worst": n1_worst,
            "h_worst": h_worst,
            "p2_worst": p2_worst,
            "n2_worst": n2_worst,
            "terms1_max": terms1_max,
            "terms2_max": terms2_max,
        }

    def forward_ref(self, digit_8x8: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        """Exact bit-for-bit integer forward pass matching H.264 weighted prediction.

        Returns (hidden_16: uint8[16], logits_10: uint8[10], predicted_digit: int).
        """
        x = (digit_8x8.reshape(64).astype(np.int32) != 0).astype(np.int32) * self.input_scale

        w1_pos = (self.W1 == 1).astype(np.int32)
        w1_neg = (self.W1 == -1).astype(np.int32)
        p1 = np.clip(w1_pos @ x + np.maximum(0, self.b1), 0, 255)
        n1 = np.clip(w1_neg @ x + np.maximum(0, -self.b1), 0, 255)

        # B_Bi(w0=2, o0=0, w1=-2, o1=0, wd=0): Clip1Y((2*p1 - 2*n1 + 1) >> 1) = Clip1Y(p1 - n1)
        h_raw = np.clip(((2 * p1 - 2 * n1 + 1) >> 1), 0, 255)

        # B_L0(w0=1, o0=0, wd=hidden_shift): Clip1Y((h_raw + (1<<(wd-1))) >> wd)
        if self.hidden_shift >= 1:
            h = np.clip((h_raw + (1 << (self.hidden_shift - 1))) >> self.hidden_shift, 0, 255)
        else:
            h = h_raw

        w2_pos = (self.W2 == 1).astype(np.int32)
        w2_neg = (self.W2 == -1).astype(np.int32)
        p2 = np.clip(w2_pos @ h + np.maximum(0, self.b2), 0, 255)
        n2 = np.clip(w2_neg @ h + np.maximum(0, -self.b2), 0, 255)

        # B_Bi(w0=2, o0=logit_offset, w1=-2, o1=logit_offset, wd=0)
        off = (self.logit_offset + self.logit_offset + 1) >> 1
        logits = np.clip(((2 * p2 - 2 * n2 + 1) >> 1) + off, 0, 255)

        pred = int(np.argmax(logits))
        return h.astype(np.uint8), logits.astype(np.uint8), pred

    def forward_batch(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized exact integer forward pass over batch X of shape (N, 8, 8)."""
        N = X.shape[0]
        x = (X.reshape(N, 64) != 0).astype(np.int32) * self.input_scale

        w1_pos = (self.W1 == 1).astype(np.int32)
        w1_neg = (self.W1 == -1).astype(np.int32)
        p1 = np.clip(x @ w1_pos.T + np.maximum(0, self.b1)[None, :], 0, 255)
        n1 = np.clip(x @ w1_neg.T + np.maximum(0, -self.b1)[None, :], 0, 255)
        h_raw = np.clip(((2 * p1 - 2 * n1 + 1) >> 1), 0, 255)
        if self.hidden_shift >= 1:
            h = np.clip((h_raw + (1 << (self.hidden_shift - 1))) >> self.hidden_shift, 0, 255)
        else:
            h = h_raw

        w2_pos = (self.W2 == 1).astype(np.int32)
        w2_neg = (self.W2 == -1).astype(np.int32)
        p2 = np.clip(h @ w2_pos.T + np.maximum(0, self.b2)[None, :], 0, 255)
        n2 = np.clip(h @ w2_neg.T + np.maximum(0, -self.b2)[None, :], 0, 255)
        off = (self.logit_offset + self.logit_offset + 1) >> 1
        logits = np.clip(((2 * p2 - 2 * n2 + 1) >> 1) + off, 0, 255)
        preds = np.argmax(logits, axis=1)
        return h.astype(np.uint8), logits.astype(np.uint8), preds


def _ternarize_capped(
    W: np.ndarray,
    max_pos: int,
    max_neg: int,
    threshold_ratio: float = 0.30,
) -> np.ndarray:
    """Quantize W to {-1, 0, +1} per row while enforcing <= max_pos (+1) and <= max_neg (-1)."""
    out = np.zeros_like(W, dtype=np.int8)
    for r in range(W.shape[0]):
        row = W[r]
        thresh = threshold_ratio * float(np.mean(np.abs(row)) + 1e-8)

        pos_idx = np.where(row > thresh)[0]
        if len(pos_idx) > max_pos:
            pos_idx = pos_idx[np.argsort(row[pos_idx])[-max_pos:]]
        out[r, pos_idx] = 1

        neg_idx = np.where(row < -thresh)[0]
        if len(neg_idx) > max_neg:
            neg_idx = neg_idx[np.argsort(row[neg_idx])[:max_neg]]
        out[r, neg_idx] = -1
    return out


def train_quantized_mlp(
    seed: int = 42,
    init_seed: int = 1,
    epochs: int = 240,
    batch_size: int = 64,
    lr: float = 0.025,
    n_train_per_class: int = 400,
    n_test_per_class: int = 30,
    input_scale: int = 8,
    hidden_shift: int = 3,
    max_fanin1: int = 22,
    max_b1: int = 24,
    max_fanin2: int = 9,
    max_b2: int = 24,
    logit_offset: int = 120,
    temp: float = 2.5,
) -> tuple[QuantizedMLP, dict[str, float]]:
    """Train a ternary-weight 64->16->10 MLP with STE + Adam in pure NumPy.

    Worst-case saturation proof with defaults:
      - Layer 1: P1, N1 <= 22 * 8 + 24 = 200 <= 255
      - Hidden:  h = (h_raw + 4) >> 3 <= (200 + 4) >> 3 = 25
      - Layer 2: P2, N2 <= 9 * 25 + 24 = 249 <= 255
    """
    X_train_full, y_train_full, X_test, y_test = make_dataset(
        seed=seed,
        n_train_per_class=n_train_per_class,
        n_test_per_class=n_test_per_class,
    )

    # Hold out 15% of training data for checkpoint selection (never touch X_test during training)
    n_val = int(0.15 * len(y_train_full))
    X_val, y_val = X_train_full[:n_val], y_train_full[:n_val]
    X_tr, y_tr = X_train_full[n_val:], y_train_full[n_val:]

    X_tr_bin = (X_tr.reshape(-1, 64) != 0).astype(np.float64)

    rng = np.random.default_rng(init_seed)
    W1 = rng.normal(0.0, 0.4, size=(16, 64))
    b1 = np.zeros(16, dtype=np.float64)
    W2 = rng.normal(0.0, 0.5, size=(10, 16))
    b2 = np.zeros(10, dtype=np.float64)

    params = [W1, b1, W2, b2]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    scale_div = float(1 << hidden_shift)
    eff_scale = input_scale / scale_div

    best_model: QuantizedMLP | None = None
    best_score = -1.0
    step = 0
    n_tr = len(y_tr)

    for epoch in range(epochs):
        lr_now = lr * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * epoch / epochs)))
        perm = rng.permutation(n_tr)

        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr_bin[idx]
            yb = y_tr[idx]
            B = len(yb)

            W1_q = _ternarize_capped(W1, max_fanin1, max_fanin1, threshold_ratio=0.30).astype(np.float64)
            b1_q = np.clip(np.rint(b1 * input_scale), -max_b1, max_b1)
            W2_q = _ternarize_capped(W2, max_fanin2, max_fanin2, threshold_ratio=0.30).astype(np.float64)
            b2_q = np.clip(np.rint(b2 * eff_scale), -max_b2, max_b2)

            z1 = (xb * input_scale) @ W1_q.T + b1_q[None, :]
            h_raw = np.clip(z1, 0.0, 255.0)
            if hidden_shift >= 1:
                h = np.floor((h_raw + (1 << (hidden_shift - 1))) / scale_div)
            else:
                h = h_raw

            logits = h @ W2_q.T + b2_q[None, :]
            scaled = logits / (temp * eff_scale)
            scaled -= scaled.max(axis=1, keepdims=True)
            exp_s = np.exp(scaled)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)

            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= (B * temp * eff_scale)

            dW2 = dlogits.T @ h
            db2 = dlogits.sum(axis=0) * eff_scale
            dh = dlogits @ W2_q

            dz1 = (dh * eff_scale) * ((z1 > 0.0) & (z1 < 255.0))
            dW1 = dz1.T @ xb
            db1 = dz1.sum(axis=0)

            step += 1
            for p, g, m_buf, v_buf in zip(params, (dW1, db1, dW2, db2), m_adam, v_adam):
                m_buf[:] = beta1 * m_buf + (1.0 - beta1) * g
                v_buf[:] = beta2 * v_buf + (1.0 - beta2) * (g * g)
                m_hat = m_buf / (1.0 - beta1 ** step)
                v_hat = v_buf / (1.0 - beta2 ** step)
                p -= lr_now * m_hat / (np.sqrt(v_hat) + eps)

            np.clip(W1, -1.5, 1.5, out=W1)
            np.clip(W2, -1.5, 1.5, out=W2)

        if epoch >= 40:
            W1_q = _ternarize_capped(W1, max_fanin1, max_fanin1, threshold_ratio=0.30)
            b1_q = np.clip(np.rint(b1 * input_scale), -max_b1, max_b1).astype(np.int32)
            W2_q = _ternarize_capped(W2, max_fanin2, max_fanin2, threshold_ratio=0.30)
            b2_q = np.clip(np.rint(b2 * eff_scale), -max_b2, max_b2).astype(np.int32)
            cand = QuantizedMLP(
                W1=W1_q,
                b1=b1_q,
                W2=W2_q,
                b2=b2_q,
                input_scale=input_scale,
                hidden_shift=hidden_shift,
                logit_offset=logit_offset,
            )
            _, val_logits, val_preds = cand.forward_batch(X_val)
            val_acc = float((val_preds == y_val).mean())
            vli = val_logits.astype(np.int32)
            true_sc = vli[np.arange(len(y_val)), y_val]
            tmp = vli.copy()
            tmp[np.arange(len(y_val)), y_val] = -999
            margin = float(np.mean(true_sc - tmp.max(axis=1)))
            score = val_acc + 1e-4 * margin
            if score > best_score:
                best_score = score
                best_model = cand

    assert best_model is not None
    bounds = best_model.verify_non_saturation()

    _, _, tr_preds = best_model.forward_batch(X_train_full)
    _, te_logits, te_preds = best_model.forward_batch(X_test)
    sh_X = np.stack([img for _, _, img in SHOWCASE_DIGITS], axis=0)
    sh_y = np.array([lbl for lbl, _, _ in SHOWCASE_DIGITS], dtype=np.int64)
    _, sh_logits, sh_preds = best_model.forward_batch(sh_X)

    metrics = {
        "train_acc": float((tr_preds == y_train_full).mean()),
        "test_acc": float((te_preds == y_test).mean()),
        "showcase_acc": float((sh_preds == sh_y).mean()),
        "showcase_correct": int((sh_preds == sh_y).sum()),
        "test_logit_min": int(te_logits.min()),
        "test_logit_max": int(te_logits.max()),
        "showcase_logit_min": int(sh_logits.min()),
        "showcase_logit_max": int(sh_logits.max()),
        **bounds,
    }
    return best_model, metrics


def get_pretrained_model() -> QuantizedMLP:
    """Return the deterministic pre-trained quantized ternary MLP."""
    from .weights import PRETRAINED_MODEL

    return PRETRAINED_MODEL


def export_weights_module(model: QuantizedMLP, path: str) -> None:
    """Serialize a QuantizedMLP cleanly to a standalone Python weights module."""
    lines = [
        '"""Pre-trained deterministic ternary weights for the H.264 64->16->10 Digit MLP."""',
        "from __future__ import annotations",
        "",
        "import numpy as np",
        "",
        "from .train import QuantizedMLP",
        "",
        "W1 = np.array([",
    ]
    for row in model.W1:
        lines.append("    [" + ", ".join(f"{int(v):2d}" for v in row) + "],")
    lines.append("], dtype=np.int8)")
    lines.append("")
    lines.append("B1 = np.array([" + ", ".join(str(int(v)) for v in model.b1) + "], dtype=np.int32)")
    lines.append("")
    lines.append("W2 = np.array([")
    for row in model.W2:
        lines.append("    [" + ", ".join(f"{int(v):2d}" for v in row) + "],")
    lines.append("], dtype=np.int8)")
    lines.append("")
    lines.append("B2 = np.array([" + ", ".join(str(int(v)) for v in model.b2) + "], dtype=np.int32)")
    lines.append("")
    lines.append(
        f"PRETRAINED_MODEL = QuantizedMLP(\n"
        f"    W1=W1,\n"
        f"    b1=B1,\n"
        f"    W2=W2,\n"
        f"    b2=B2,\n"
        f"    input_scale={model.input_scale},\n"
        f"    hidden_shift={model.hidden_shift},\n"
        f"    logit_offset={model.logit_offset},\n"
        f")\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    model, metrics = train_quantized_mlp()
    print("Training metrics:", metrics)
    export_weights_module(model, "vpu8/nn/weights.py")
    print("Wrote vpu8/nn/weights.py")
