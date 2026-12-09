"""Offline verification of the H.264 Hardware Neural Network Engine.

Verifies:
  1. 100% bit-exact agreement (hidden_16, logits_10, predicted_digit, full Y-plane)
     across forward_ref, RefH264Decoder, and /opt/homebrew/bin/ffmpeg on all 20
     showcase digits (0..9 clean + noisy/handwritten).
  2. >= 95% accuracy on held-out augmented test digits (200 and 300 samples)
     and 100% bit-exact verification of a batch of 20 held-out test digits in ffmpeg.
  3. Mathematical non-saturation proof (all intermediates strictly in [0, 255])
     plus extreme all-zero / all-one input checks.
  4. Compact bitstream size: num_frames <= 32 (exact multiple of 16) and
     LZSS-compressed net_bytes < 20 KiB.
"""
from __future__ import annotations

import shutil
import subprocess
import unittest

import numpy as np

from vpu8.h264 import RefH264Decoder
from vpu8.nn import (
    SHOWCASE_DIGITS,
    compile_nn_to_h264,
    get_pretrained_model,
    make_dataset,
)
from vpu8.runtime.pi import _lz_encode

FFMPEG_BIN = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"


def decode_ffmpeg(stream: bytes, width: int, height: int) -> list[np.ndarray]:
    """Decode an Annex-B H.264 bitstream to cropped Y-planes via ffmpeg."""
    proc = subprocess.run(
        [
            FFMPEG_BIN,
            "-loglevel",
            "error",
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "pipe:1",
        ],
        input=stream,
        capture_output=True,
        check=True,
    )
    frame_bytes = width * height * 3 // 2
    assert len(proc.stdout) % frame_bytes == 0, (
        f"Unexpected raw YUV length {len(proc.stdout)} for {width}x{height}"
    )
    n_frames = len(proc.stdout) // frame_bytes
    y_bytes = width * height
    return [
        np.frombuffer(proc.stdout[i * frame_bytes : i * frame_bytes + y_bytes], dtype=np.uint8)
        .reshape(height, width)
        .copy()
        for i in range(n_frames)
    ]


class TestH264NeuralNet(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = get_pretrained_model()
        cls.nn = compile_nn_to_h264(cls.model, width=320, height=240)

    def test_bitstream_budget_and_non_saturation(self) -> None:
        bounds = self.model.verify_non_saturation()
        self.assertLessEqual(bounds["p1_worst"], 255)
        self.assertLessEqual(bounds["n1_worst"], 255)
        self.assertLessEqual(bounds["p2_worst"], 255)
        self.assertLessEqual(bounds["n2_worst"], 255)

        self.assertEqual(self.nn.num_frames % 16, 0)
        self.assertLessEqual(self.nn.num_frames, 32)

        lz = _lz_encode(self.nn.net_bytes)
        self.assertLess(len(lz), 20 * 1024, f"LZSS net_bytes {len(lz)} >= 20 KiB")

    def test_showcase_20_digits_bit_exact_ref_and_ffmpeg(self) -> None:
        self.assertEqual(len(SHOWCASE_DIGITS), 20)
        # Decode all 20 showcase digits in a single concatenated FFmpeg run AND individually in RefH264Decoder
        concat_stream = b"".join(self.nn.infer_stream(img) for _, _, img in SHOWCASE_DIGITS)
        ff_all = decode_ffmpeg(concat_stream, self.nn.width, self.nn.height)
        stride = 1 + self.nn.num_frames
        self.assertEqual(len(ff_all), len(SHOWCASE_DIGITS) * stride)

        for idx, (label, name, img) in enumerate(SHOWCASE_DIGITS):
            h_ref, l_ref, p_ref = self.nn.forward_ref(img)
            self.assertEqual(p_ref, label, f"Model misclassified showcase {name}: got {p_ref}")
            self.assertGreaterEqual(int(l_ref.min()), 1)
            self.assertLessEqual(int(l_ref.max()), 254)

            ref_frames = RefH264Decoder().decode_stream(self.nn.infer_stream(img))
            self.assertEqual(len(ref_frames), stride)

            ff_slice = ff_all[idx * stride : (idx + 1) * stride]
            # On the first digit, verify every single intermediate frame (0..K) pixel-for-pixel
            if idx == 0:
                for f_i in range(stride):
                    self.assertTrue(
                        np.array_equal(ref_frames[f_i], ff_slice[f_i]),
                        f"Intermediate frame {f_i} mismatch between RefH264Decoder and ffmpeg",
                    )
            else:
                self.assertTrue(
                    np.array_equal(ref_frames[-1], ff_slice[-1]),
                    f"Final Y-plane mismatch on {name}",
                )

            h_dec, l_dec, p_dec = self.nn.read_outputs_from_y(ff_slice[-1])
            self.assertTrue(np.array_equal(h_ref, h_dec), f"Hidden mismatch on {name}")
            self.assertTrue(np.array_equal(l_ref, l_dec), f"Logits mismatch on {name}")
            self.assertEqual(p_ref, p_dec)
            self.assertEqual(p_dec, label)

            in_dec = self.nn.read_input_from_y(ff_slice[-1])
            expected_in = (img != 0).astype(np.uint8) * np.uint8(self.model.input_scale)
            self.assertTrue(np.array_equal(in_dec, expected_in), f"Carried input mismatch on {name}")

    def test_heldout_accuracy_and_ffmpeg_batch_20(self) -> None:
        # Check held-out accuracy on 200 and 300 noisy handwritten digits
        for n_per_class in (20, 30):
            _, _, X_test, y_test = make_dataset(seed=42, n_test_per_class=n_per_class)
            _, logits, preds = self.model.forward_batch(X_test)
            acc = float((preds == y_test).mean())
            self.assertGreaterEqual(acc, 0.95, f"Held-out accuracy {acc:.4f} < 0.95 (N={len(y_test)})")
            self.assertGreaterEqual(int(logits.min()), 1)
            self.assertLessEqual(int(logits.max()), 254)

        # Verify a batch of 20 held-out noisy test digits bit-exact through real ffmpeg
        _, _, X_test, y_test = make_dataset(seed=42, n_test_per_class=30)
        batch_X = X_test[:20]
        batch_y = y_test[:20]
        concat = b"".join(self.nn.infer_stream(img) for img in batch_X)
        ff_frames = decode_ffmpeg(concat, self.nn.width, self.nn.height)
        stride = 1 + self.nn.num_frames
        self.assertEqual(len(ff_frames), 20 * stride)

        correct = 0
        for i in range(20):
            img = batch_X[i]
            h_ref, l_ref, p_ref = self.nn.forward_ref(img)
            y_final = ff_frames[(i + 1) * stride - 1]
            h_ff, l_ff, p_ff = self.nn.read_outputs_from_y(y_final)
            self.assertTrue(np.array_equal(h_ref, h_ff), f"Test sample {i} hidden mismatch")
            self.assertTrue(np.array_equal(l_ref, l_ff), f"Test sample {i} logits mismatch")
            self.assertEqual(p_ref, p_ff)
            if p_ff == int(batch_y[i]):
                correct += 1
        self.assertGreaterEqual(correct, 19, f"Expected >= 19/20 on test batch, got {correct}/20")

    def test_extreme_inputs_zero_overflow(self) -> None:
        for img in (np.zeros((8, 8), dtype=np.uint8), np.ones((8, 8), dtype=np.uint8)):
            stream = self.nn.infer_stream(img)
            h_ref, l_ref, p_ref = self.nn.forward_ref(img)
            ref_frames = RefH264Decoder().decode_stream(stream)
            ff_frames = decode_ffmpeg(stream, self.nn.width, self.nn.height)
            self.assertTrue(np.array_equal(ref_frames[-1], ff_frames[-1]))
            h_dec, l_dec, p_dec = self.nn.read_outputs_from_y(ff_frames[-1])
            self.assertTrue(np.array_equal(h_ref, h_dec))
            self.assertTrue(np.array_equal(l_ref, l_dec))
            self.assertEqual(p_ref, p_dec)


if __name__ == "__main__":
    unittest.main(verbosity=2)
