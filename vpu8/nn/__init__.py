"""Hardware Neural Network Inference Engine running inside an H.264 Video Decoder."""
from __future__ import annotations

from .compiler import H264NeuralNet, compile_nn_to_h264
from .dataset import (
    DIGIT_PROTOTYPES,
    SHOWCASE_DIGITS,
    augment_digit,
    format_digit_ascii,
    make_dataset,
    shift_bitmap,
)
from .train import QuantizedMLP, get_pretrained_model, train_quantized_mlp

__all__ = [
    "DIGIT_PROTOTYPES",
    "H264NeuralNet",
    "QuantizedMLP",
    "SHOWCASE_DIGITS",
    "augment_digit",
    "compile_nn_to_h264",
    "format_digit_ascii",
    "get_pretrained_model",
    "make_dataset",
    "shift_bitmap",
    "train_quantized_mlp",
]
