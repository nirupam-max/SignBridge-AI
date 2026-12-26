"""MediaPipe hand landmark extraction, normalization, and overlay drawing."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from config import FEATURE_DIM

logger = logging.getLogger(__name__)


@dataclass
class HandDetectionResult:
    """Structured output of processing a single BGR/RGB frame."""

    features: np.ndarray
    left_detected: bool = False
    right_detected: bool = False
    hands_count: int = 0
    raw_results: Any = None
    handedness_labels: list[str] = field(default_factory=list)

    @property
    def tracking_status(self) -> str:
        if self.left_detected and self.right_detected:
            return "both"
        if self.left_detected:
            return "left"
        if self.right_detected:
            return "right"
        return "none"

    @property
    def has_hands(self) -> bool:
        return self.hands_count > 0


def extract_landmarks_legacy_v1(results: Any) -> tuple[np.ndarray, bool, bool, list[str]]:
    """EXACT legacy feature extraction used to train GestureTalk's isl_lstm_model.keras.

    Preserving this exact transformation is required so the existing model produces
    accurate predictions without retraining.
    """
    left = [0.0] * 63
    right = [0.0] * 63
    left_detected = False
    right_detected = False
    labels: list[str] = []

    if results is not None and results.multi_hand_landmarks and results.multi_handedness:
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            hand_label = results.multi_handedness[idx].classification[0].label
            labels.append(hand_label)

            coords: list[float] = []
            for lm in hand_landmarks.landmark:
                coords.extend([lm.x, lm.y, lm.z])

            if hand_label == "Left":
                left = coords
                left_detected = True
            else:
                right = coords
                right_detected = True

    points = np.array(left + right, dtype=np.float32).reshape(42, 3)

    base = points[0].copy()
    points = points - base

    scale = float(np.linalg.norm(points[12][:2]))
    if scale == 0.0 or not np.isfinite(scale):
        scale = 1.0

    points = points / scale
    return points.reshape(-1).astype(np.float32), left_detected, right_detected, labels


def _normalize_single_hand(coords: list[float]) -> np.ndarray:
    """Wrist-centered, palm-size-scaled normalization for a single 21-point hand."""
    pts = np.array(coords, dtype=np.float32).reshape(21, 3)
    wrist = pts[0].copy()
    pts = pts - wrist
    scale = float(np.linalg.norm(pts[9][:2]))  # wrist -> middle MCP
    if scale < 1e-6 or not np.isfinite(scale):
        scale = float(np.linalg.norm(pts[12][:2]))
    if scale < 1e-6 or not np.isfinite(scale):
        scale = 1.0
    return (pts / scale).reshape(-1)


def extract_landmarks_per_hand_v2(results: Any) -> tuple[np.ndarray, bool, bool, list[str]]:
    """Improved per-hand normalization for newly trained model versions.

    Normalizes left and right hands independently so single right-hand signs are
    translation- and scale-invariant. Do NOT use with legacy isl_lstm_model.keras.
    """
    left = np.zeros(63, dtype=np.float32)
    right = np.zeros(63, dtype=np.float32)
    left_detected = False
    right_detected = False
    labels: list[str] = []

    if results is not None and results.multi_hand_landmarks and results.multi_handedness:
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            hand_label = results.multi_handedness[idx].classification[0].label
            labels.append(hand_label)

            coords: list[float] = []
            for lm in hand_landmarks.landmark:
                coords.extend([lm.x, lm.y, lm.z])

            norm = _normalize_single_hand(coords)
            if hand_label == "Left":
                left = norm
                left_detected = True
            else:
                right = norm
                right_detected = True

    features = np.concatenate([left, right]).astype(np.float32)
    if features.shape[0] != FEATURE_DIM:
        raise ValueError(f"Expected {FEATURE_DIM} features, got {features.shape[0]}")
    return features, left_detected, right_detected, labels


def extract_features(results: Any, mode: str = "legacy_v1") -> tuple[np.ndarray, bool, bool, list[str]]:
    """Dispatch landmark extraction based on the active model's feature mode."""
    if mode == "per_hand_v2":
        return extract_landmarks_per_hand_v2(results)
    return extract_landmarks_legacy_v1(results)


class HandLandmarkTracker:
    """Lazy-initialized MediaPipe Hands tracker with clean overlay rendering."""

    def __init__(
        self,
        max_num_hands: int = 2,
        model_complexity: int = 0,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.6,
    ) -> None:
        self.max_num_hands = max_num_hands
        self.model_complexity = model_complexity
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self._mp_hands = None
        self._mp_drawing = None
        self._hands = None
        self._error: str | None = None

    @property
    def is_ready(self) -> bool:
        return self._hands is not None

    @property
    def error(self) -> str | None:
        return self._error

    def ensure_initialized(self) -> bool:
        if self._hands is not None:
            return True
        try:
            import mediapipe as mp

            self._mp_hands = mp.solutions.hands
            self._mp_drawing = mp.solutions.drawing_utils
            self._hands = self._mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=self.max_num_hands,
                model_complexity=self.model_complexity,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._error = None
            logger.info("MediaPipe Hands initialized (complexity=%s)", self.model_complexity)
            return True
        except Exception as exc:
            self._error = f"MediaPipe initialization failed: {exc}"
            logger.exception("Failed to initialize MediaPipe Hands")
            return False

    def process(self, bgr_frame: np.ndarray, extractor_mode: str = "legacy_v1") -> HandDetectionResult:
        if not self.ensure_initialized():
            return HandDetectionResult(features=np.zeros(FEATURE_DIM, dtype=np.float32))

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)

        features, left_ok, right_ok, labels = extract_features(results, mode=extractor_mode)
        return HandDetectionResult(
            features=features,
            left_detected=left_ok,
            right_detected=right_ok,
            hands_count=int(left_ok) + int(right_ok),
            raw_results=results,
            handedness_labels=labels,
        )

    def draw_landmarks(self, bgr_frame: np.ndarray, detection: HandDetectionResult) -> np.ndarray:
        """Draw crisp color-coded Left/Right hand skeletons onto the frame."""
        if (
            self._mp_hands is None
            or self._mp_drawing is None
            or detection.raw_results is None
            or not detection.raw_results.multi_hand_landmarks
        ):
            return bgr_frame

        h, w = bgr_frame.shape[:2]
        handedness_list = detection.raw_results.multi_handedness or []

        for idx, hand_lms in enumerate(detection.raw_results.multi_hand_landmarks):
            hand_label = (
                handedness_list[idx].classification[0].label
                if idx < len(handedness_list)
                else "Hand"
            )
            # Teal for Left, Amber for Right (BGR format)
            conn_color = (166, 184, 20) if hand_label == "Left" else (36, 191, 251)
            dot_color = (240, 240, 240)

            self._mp_drawing.draw_landmarks(
                bgr_frame,
                hand_lms,
                self._mp_hands.HAND_CONNECTIONS,
                self._mp_drawing.DrawingSpec(color=dot_color, thickness=2, circle_radius=3),
                self._mp_drawing.DrawingSpec(color=conn_color, thickness=2, circle_radius=2),
            )

            wrist = hand_lms.landmark[0]
            px, py = int(wrist.x * w), int(wrist.y * h)
            badge = "L" if hand_label == "Left" else "R"
            cv2.rectangle(bgr_frame, (px - 14, py + 8), (px + 14, py + 30), conn_color, -1)
            cv2.putText(
                bgr_frame,
                badge,
                (px - 6, py + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 23, 42),
                2,
                cv2.LINE_AA,
            )
        return bgr_frame

    def close(self) -> None:
        if self._hands is not None:
            try:
                self._hands.close()
            except Exception:
                pass
            self._hands = None
