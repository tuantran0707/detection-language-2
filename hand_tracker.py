"""Wrapper cho MediaPipe Hands: phát hiện 21 landmark và chuẩn hóa thành vector đặc trưng."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

import config


class HandTracker:
    """Trích xuất 21 landmark bàn tay và chuẩn hóa về vector 42 chiều (x, y)."""

    def __init__(
        self,
        max_hands: int = config.MP_MAX_HANDS,
        det_conf: float = config.MP_DETECTION_CONF,
        track_conf: float = config.MP_TRACKING_CONF,
    ) -> None:
        self._mp_hands = mp.solutions.hands
        self._mp_draw = mp.solutions.drawing_utils
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=det_conf,
            min_tracking_confidence=track_conf,
        )

    def close(self) -> None:
        self._hands.close()

    # ------------------------------------------------------------------
    def process(self, bgr_frame: np.ndarray) -> Tuple[Optional[np.ndarray], object]:
        """Chạy MediaPipe trên 1 frame BGR.

        Returns:
            features: vector (42,) đã chuẩn hóa, hoặc None nếu không có tay.
            results : raw MediaPipe results (để vẽ overlay).
        """
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)

        if not results.multi_hand_landmarks:
            return None, results

        # Chỉ lấy bàn tay đầu tiên
        hand = results.multi_hand_landmarks[0]
        features = self._landmarks_to_features(hand)
        return features, results

    # ------------------------------------------------------------------
    @staticmethod
    def _landmarks_to_features(hand_landmarks) -> np.ndarray:
        """Chuẩn hóa landmark:
        1. Dịch gốc về cổ tay (landmark 0).
        2. Scale theo khoảng cách lớn nhất từ cổ tay đến các điểm còn lại.
        Mục đích: bất biến với vị trí và kích thước bàn tay trong khung hình.
        """
        pts = np.array(
            [[lm.x, lm.y] for lm in hand_landmarks.landmark], dtype=np.float32
        )  # (21, 2)
        # 1. Dịch
        pts -= pts[0]
        # 2. Scale
        max_dist = float(np.linalg.norm(pts, axis=1).max())
        if max_dist < 1e-6:
            return pts.flatten()
        pts /= max_dist
        return pts.flatten()  # shape (42,)

    # ------------------------------------------------------------------
    def draw(self, frame: np.ndarray, results) -> None:
        if not results.multi_hand_landmarks:
            return
        for hand in results.multi_hand_landmarks:
            self._mp_draw.draw_landmarks(
                frame, hand, self._mp_hands.HAND_CONNECTIONS
            )


FEATURE_DIM = 42  # 21 điểm * (x, y)
