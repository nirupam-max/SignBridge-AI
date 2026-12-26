"""End-to-end SignBridge AI real-time processing pipeline."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Iterator

import cv2
import numpy as np

from config import DEFAULT_CAMERA_INDEX, DEFAULT_INFERENCE_STRIDE, SEQUENCE_LENGTH
from signbridge.alphabet import (
    AlphabetDatasetManager,
    AlphabetPrediction,
    AlphabetRecognizer,
    extract_alphabet_features,
)
from signbridge.camera import CameraManager
from signbridge.dataset_manager import DatasetManager
from signbridge.landmarks import HandLandmarkTracker
from signbridge.recognizer import GestureRecognizer, PredictionResult
from signbridge.sentence_builder import SentenceBuilder

logger = logging.getLogger(__name__)


class SignBridgePipeline:
    """Runs camera -> MediaPipe landmarks -> LSTM inference -> sentence builder in one worker thread."""

    def __init__(
        self,
        recognizer: GestureRecognizer,
        sentence_builder: SentenceBuilder,
        dataset_manager: DatasetManager,
        alphabet_recognizer: AlphabetRecognizer | None = None,
        alphabet_dataset: AlphabetDatasetManager | None = None,
        camera_index: int = DEFAULT_CAMERA_INDEX,
        inference_stride: int = DEFAULT_INFERENCE_STRIDE,
    ) -> None:
        self.camera = CameraManager(camera_index=camera_index)
        self.tracker = HandLandmarkTracker()
        self.recognizer = recognizer
        self.sentence_builder = sentence_builder
        self.dataset_manager = dataset_manager
        self.alphabet_recognizer = alphabet_recognizer or AlphabetRecognizer()
        self.alphabet_dataset = alphabet_dataset or AlphabetDatasetManager()
        self.inference_stride = max(1, int(inference_stride))

        self.show_landmarks: bool = True
        self.mirror: bool = True
        self.recognition_mode: str = "words"  # words | alphabet

        # Fingerspelling word buffer (in alphabet mode)
        self._letter_lock = threading.Lock()
        self._spelled_word: str = ""
        self._last_letter: str | None = None
        self._letter_hold_count: int = 0
        self._letter_hold_target: int = 6
        self._letter_await_release: bool = False
        self._letter_no_hand_ticks: int = 0
        self._last_alpha_pred = AlphabetPrediction()

        # Single-frame alphabet sample capture queue (from Studio)
        self._alpha_capture_label: str | None = None
        self._alpha_capture_remaining: int = 0
        self._alpha_capture_saved: int = 0
        self._alpha_capture_status: str = "idle"
        self._alpha_capture_message: str = ""

        # Live performance telemetry
        self.pipeline_fps: float = 0.0
        self.last_infer_ms: float = 0.0

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._frame_cond = threading.Condition()
        self._latest_jpeg: bytes | None = None
        self._frame_seq: int = 0

        self._state_lock = threading.Lock()
        self._last_prediction = PredictionResult()
        self._tracking_status: str = "none"
        self._hands_count: int = 0
        self._left_detected: bool = False
        self._right_detected: bool = False
        self._last_error: str | None = None

        # Studio sequence recording state (reuses the same camera thread cleanly!)
        self._record_lock = threading.Lock()
        self._recording_active: bool = False
        self._recording_label: str | None = None
        self._recording_mode: str = "per_hand_v2"
        self._recording_frames: list[np.ndarray] = []
        self._recording_countdown_until: float = 0.0
        self._recording_status: str = "idle"  # idle | countdown | recording | saved | error
        self._recording_message: str = ""
        self._recording_saved_info: dict[str, Any] | None = None

    def start(self) -> tuple[bool, str | None]:
        if self._thread is not None and self._thread.is_alive() and self.camera.is_running:
            return True, None

        self.stop()

        ok, err = self.camera.open()
        if not ok:
            with self._state_lock:
                self._last_error = err
            return False, err

        self.recognizer.reset_buffers()
        self._stop_event.clear()
        with self._state_lock:
            self._last_error = None
            self._last_prediction = PredictionResult()
            self._tracking_status = "none"
            self._hands_count = 0

        self._thread = threading.Thread(target=self._worker_loop, name="signbridge-worker", daemon=True)
        self._thread.start()
        logger.info("SignBridge pipeline worker started")
        return True, None

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._thread = None
        self.camera.release()
        with self._frame_cond:
            self._latest_jpeg = None
            self._frame_cond.notify_all()
        with self._state_lock:
            self._tracking_status = "none"
            self._hands_count = 0
            self._left_detected = False
            self._right_detected = False
            self._last_prediction = PredictionResult()
        self.cancel_recording()

    def set_mode(self, mode: str) -> str:
        clean = "alphabet" if mode == "alphabet" else "words"
        with self._state_lock:
            self.recognition_mode = clean
            self._last_prediction = PredictionResult()
        self.recognizer.reset_buffers()
        self.alphabet_recognizer.reset()
        with self._letter_lock:
            self._letter_hold_count = 0
            self._letter_await_release = False
            self._last_letter = None
            self._last_alpha_pred = AlphabetPrediction()
        return clean

    def letter_action(self, action: str) -> dict[str, Any]:
        with self._letter_lock:
            if action == "backspace":
                self._spelled_word = self._spelled_word[:-1]
            elif action == "clear":
                self._spelled_word = ""
            elif action == "space":
                word = self._spelled_word.strip()
                if word:
                    self.sentence_builder.add_custom_text(word)
                self._spelled_word = ""
            return {"spelled_word": self._spelled_word}

    def start_alphabet_capture(self, label: str, count: int = 30) -> tuple[bool, str]:
        if not self.camera.is_running:
            ok, err = self.start()
            if not ok:
                return False, err or "Camera could not be started."
        clean = label.strip().upper()
        if not clean or not clean.isalnum() or len(clean) > 4:
            return False, "Label must be 1–4 alphanumeric characters (e.g. A, B, 5)."
        with self._letter_lock:
            self._alpha_capture_label = clean
            self._alpha_capture_remaining = max(5, min(100, int(count)))
            self._alpha_capture_saved = 0
            self._alpha_capture_status = "capturing"
            self._alpha_capture_message = f"Capturing {clean}..."
        return True, f"Capturing {count} samples for '{clean}'."

    def _worker_loop(self) -> None:
        frame_counter = 0
        consecutive_failures = 0
        last_loop_ts = time.perf_counter()

        while not self._stop_event.is_set():
            ok, frame = self.camera.read()
            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 15:
                    msg = "Lost video stream from webcam."
                    logger.error(msg)
                    with self._state_lock:
                        self._last_error = msg
                    self.camera.status = "error"
                    self.camera.error = msg
                    break
                time.sleep(0.01)
                continue

            consecutive_failures = 0
            if self.mirror:
                frame = cv2.flip(frame, 1)

            with self._record_lock:
                rec_active = self._recording_active
                rec_mode = self._recording_mode

            extractor_mode = rec_mode if rec_active else self.recognizer.extractor_mode
            t_proc = time.perf_counter()
            detection = self.tracker.process(frame, extractor_mode=extractor_mode)

            if self.show_landmarks and detection.has_hands:
                self.tracker.draw_landmarks(frame, detection)

            # Single-frame alphabet Studio capture takes priority when active
            with self._letter_lock:
                cap_rem = self._alpha_capture_remaining
                cap_lbl = self._alpha_capture_label
            if cap_rem > 0 and cap_lbl:
                alpha_feat, alpha_ok = extract_alphabet_features(detection.raw_results)
                if alpha_ok and alpha_feat is not None:
                    self.alphabet_dataset.append_sample(cap_lbl, alpha_feat)
                    with self._letter_lock:
                        self._alpha_capture_remaining -= 1
                        self._alpha_capture_saved += 1
                        if self._alpha_capture_remaining == 0:
                            self._alpha_capture_status = "done"
                            self._alpha_capture_message = (
                                f"Captured {self._alpha_capture_saved} samples for '{cap_lbl}'!"
                            )
                        else:
                            self._alpha_capture_message = (
                                f"Captured {self._alpha_capture_saved} for '{cap_lbl}' "
                                f"({self._alpha_capture_remaining} left)"
                            )
            elif rec_active:
                self._handle_recording_step(frame, detection)
            elif self.recognition_mode == "alphabet":
                alpha_feat, alpha_ok = extract_alphabet_features(detection.raw_results)
                apred = self.alphabet_recognizer.predict(alpha_feat, alpha_ok)
                with self._letter_lock:
                    self._last_alpha_pred = apred
                    if not alpha_ok or not apred.label:
                        self._letter_no_hand_ticks += 1
                        self._letter_hold_count = max(0, self._letter_hold_count - 1)
                        if self._letter_no_hand_ticks >= 5:
                            self._letter_await_release = False
                            self._last_letter = None
                    else:
                        self._letter_no_hand_ticks = 0
                        if self._letter_await_release and apred.label == self._last_letter:
                            self._letter_hold_count = 0
                        else:
                            if apred.label == self._last_letter:
                                self._letter_hold_count += 1
                            else:
                                self._letter_await_release = False
                                self._last_letter = apred.label
                                self._letter_hold_count = 1
                            if self._letter_hold_count >= self._letter_hold_target:
                                self._spelled_word += apred.label
                                self._letter_await_release = True
                                self._letter_hold_count = 0
            else:
                frame_counter += 1
                if frame_counter % self.inference_stride == 0:
                    pred = self.recognizer.push_features_and_predict(
                        detection.features, has_hands=detection.has_hands
                    )
                    self.sentence_builder.update(pred.label, has_hands=detection.has_hands)
                    with self._state_lock:
                        self._last_prediction = pred

            self.last_infer_ms = round((time.perf_counter() - t_proc) * 1000.0, 1)

            with self._state_lock:
                self._tracking_status = detection.tracking_status
                self._hands_count = detection.hands_count
                self._left_detected = detection.left_detected
                self._right_detected = detection.right_detected

            encoded_ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
            if encoded_ok:
                now_loop = time.perf_counter()
                dt_loop = now_loop - last_loop_ts
                last_loop_ts = now_loop
                if dt_loop > 0:
                    inst = 1.0 / dt_loop
                    self.pipeline_fps = (
                        round(0.8 * self.pipeline_fps + 0.2 * inst, 1)
                        if self.pipeline_fps
                        else round(inst, 1)
                    )
                with self._frame_cond:
                    self._latest_jpeg = buf.tobytes()
                    self._frame_seq += 1
                    self._frame_cond.notify_all()

        with self._frame_cond:
            self._frame_cond.notify_all()

    def _handle_recording_step(self, frame: np.ndarray, detection: Any) -> None:
        now = time.monotonic()
        with self._record_lock:
            if not self._recording_active:
                return
            if now < self._recording_countdown_until:
                remaining = int(np.ceil(self._recording_countdown_until - now))
                self._recording_status = "countdown"
                self._recording_message = f"Get ready... {remaining}"
                cv2.putText(
                    frame,
                    f"RECORDING IN {remaining}",
                    (24, 48),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (36, 191, 251),
                    3,
                    cv2.LINE_AA,
                )
                return

            self._recording_status = "recording"
            self._recording_frames.append(detection.features.copy())
            count = len(self._recording_frames)
            self._recording_message = f"Recording {count}/{SEQUENCE_LENGTH}..."
            cv2.putText(
                frame,
                f"REC {self._recording_label}: {count}/{SEQUENCE_LENGTH}",
                (24, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (68, 68, 239),
                3,
                cv2.LINE_AA,
            )
            if count < SEQUENCE_LENGTH:
                return

            # Finished capturing SEQUENCE_LENGTH frames
            frames_copy = list(self._recording_frames)
            label_copy = self._recording_label or ""
            mode_copy = self._recording_mode
            self._recording_active = False
            self._recording_frames = []

        try:
            saved = self.dataset_manager.save_sequence(
                label_copy, frames_copy, extractor_mode=mode_copy
            )
            with self._record_lock:
                self._recording_status = "saved"
                self._recording_saved_info = saved
                self._recording_message = (
                    f"Saved sequence #{saved['sequence_id']} for {saved['label']} "
                    f"({saved['non_zero_frames']}/{SEQUENCE_LENGTH} frames with hands)."
                )
        except Exception as exc:
            with self._record_lock:
                self._recording_status = "error"
                self._recording_message = str(exc)

    def start_recording(
        self, label: str, countdown_seconds: float = 2.0, extractor_mode: str = "per_hand_v2"
    ) -> tuple[bool, str]:
        if not self.camera.is_running:
            ok, err = self.start()
            if not ok:
                return False, err or "Camera could not be started."
        with self._record_lock:
            self._recording_active = True
            self._recording_label = label
            self._recording_mode = extractor_mode
            self._recording_frames = []
            self._recording_countdown_until = time.monotonic() + max(0.0, float(countdown_seconds))
            self._recording_status = "countdown" if countdown_seconds > 0 else "recording"
            self._recording_message = "Preparing to record..."
            self._recording_saved_info = None
        return True, "Recording started."

    def cancel_recording(self) -> None:
        with self._record_lock:
            self._recording_active = False
            self._recording_frames = []
            if self._recording_status in ("countdown", "recording"):
                self._recording_status = "idle"
                self._recording_message = "Recording cancelled."

    def get_recording_status(self) -> dict[str, Any]:
        with self._record_lock:
            return {
                "active": self._recording_active,
                "status": self._recording_status,
                "label": self._recording_label,
                "frames_captured": len(self._recording_frames),
                "sequence_length": SEQUENCE_LENGTH,
                "message": self._recording_message,
                "saved": self._recording_saved_info,
                "extractor_mode": self._recording_mode,
            }

    def mjpeg_generator(self) -> Iterator[bytes]:
        last_seq = -1
        while not self._stop_event.is_set() and self.camera.is_running:
            with self._frame_cond:
                if self._frame_seq == last_seq:
                    self._frame_cond.wait(timeout=1.0)
                if self._latest_jpeg is None or self._frame_seq == last_seq:
                    continue
                jpg = self._latest_jpeg
                last_seq = self._frame_seq

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                + jpg
                + b"\r\n"
            )

    def get_state(self) -> dict[str, Any]:
        with self._state_lock:
            pred = self._last_prediction
            tracking = self._tracking_status
            hands_count = self._hands_count
            left_ok = self._left_detected
            right_ok = self._right_detected
            cam_error = self._last_error or self.camera.error

        with self._letter_lock:
            apred = self._last_alpha_pred
            spelled = self._spelled_word
            alpha_hold_pct = min(
                100, round((self._letter_hold_count / max(1, self._letter_hold_target)) * 100)
            )
            alpha_cap = {
                "status": self._alpha_capture_status,
                "label": self._alpha_capture_label,
                "remaining": self._alpha_capture_remaining,
                "saved": self._alpha_capture_saved,
                "message": self._alpha_capture_message,
            }

        sent = self.sentence_builder.snapshot()
        active_is_alpha = self.recognition_mode == "alphabet"
        return {
            "camera_status": self.camera.status,
            "camera_running": self.camera.is_running,
            "camera_fps": self.pipeline_fps or self.camera.fps,
            "inference_ms": self.last_infer_ms,
            "camera_error": cam_error,
            "show_landmarks": self.show_landmarks,
            "mirror": self.mirror,
            "recognition_mode": self.recognition_mode,
            "tracking_status": tracking,
            "hands_count": hands_count,
            "left_detected": left_ok,
            "right_detected": right_ok,
            "mediapipe_error": self.tracker.error,
            "current_sign": apred.label if active_is_alpha else pred.label,
            "current_sign_raw": apred.raw_label if active_is_alpha else pred.raw_label,
            "confidence": apred.confidence if active_is_alpha else pred.confidence,
            "raw_confidence": apred.raw_confidence if active_is_alpha else pred.raw_confidence,
            "top_k": (apred.top_k or []) if active_is_alpha else (pred.top_k or []),
            "buffer_fill": pred.buffer_fill,
            "buffer_size": pred.buffer_size,
            "spelled_word": spelled,
            "alphabet_hold_progress": alpha_hold_pct,
            "alphabet_capture": alpha_cap,
            "recording": self.get_recording_status(),
            **sent,
        }
