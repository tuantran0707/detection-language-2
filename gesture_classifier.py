"""Inference TFLite cho cử chỉ bàn tay. Hoạt động trên cả tflite-runtime (Pi) và TensorFlow (PC)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

import config


def _load_interpreter(model_path: Path):
    try:
        from tflite_runtime.interpreter import Interpreter  # type: ignore
        return Interpreter(model_path=str(model_path))
    except ImportError:
        import tensorflow as tf
        return tf.lite.Interpreter(model_path=str(model_path))


class GestureClassifier:
    def __init__(
        self,
        model_path: Path = config.TFLITE_PATH,
        labels_path: Path = config.LABELS_PATH,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Chưa có model {model_path}. Chạy train.py trước.")
        self.labels = labels_path.read_text(encoding="utf-8").splitlines()

        self.interpreter = _load_interpreter(model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

    def predict(self, features: np.ndarray) -> tuple[str, float]:
        """features: vector (FEATURE_DIM,). Trả về (label, confidence)."""
        x = features.astype(np.float32).reshape(1, -1)
        self.interpreter.set_tensor(self.input_details[0]["index"], x)
        self.interpreter.invoke()
        probs = self.interpreter.get_tensor(self.output_details[0]["index"])[0]
        idx = int(np.argmax(probs))
        return self.labels[idx], float(probs[idx])
