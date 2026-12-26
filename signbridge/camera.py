"""Thread-safe local webcam manager with Windows DirectShow support."""

from __future__ import annotations

import logging
import platform
import threading
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraManager:
    """Manages opening, reading, and releasing the local webcam safely."""

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self.status: str = "stopped"  # stopped | starting | running | error
        self.error: str | None = None
        self.fps: float = 0.0
        self._last_frame_ts: float = 0.0

    def open(self) -> tuple[bool, str | None]:
        with self._lock:
            if self._cap is not None and self._cap.isOpened():
                self.status = "running"
                self.error = None
                return True, None

            self.status = "starting"
            self.error = None

            backends = []
            if platform.system() == "Windows":
                backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
            else:
                backends = [cv2.CAP_ANY]

            cap = None
            for backend in backends:
                try:
                    candidate = cv2.VideoCapture(self.camera_index, backend)
                    if candidate.isOpened():
                        cap = candidate
                        logger.info(
                            "Opened camera index=%s using backend=%s",
                            self.camera_index,
                            backend,
                        )
                        break
                    candidate.release()
                except Exception as exc:
                    logger.warning("Camera backend %s failed: %s", backend, exc)

            if cap is None:
                self.status = "error"
                self.error = (
                    f"Could not open webcam (index {self.camera_index}). "
                    "Check camera permissions, ensure no other app is using it, "
                    "or verify a webcam is connected."
                )
                logger.error(self.error)
                return False, self.error

            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            # Request MJPG and high FPS so cameras that support 60 FPS unlock it natively;
            # cameras capped at 30 FPS will cleanly run at their maximum hardware FPS.
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, 60)

            # Warm up with one test read
            ret, _ = cap.read()
            if not ret:
                cap.release()
                self.status = "error"
                self.error = (
                    "Webcam opened but returned no video frame. "
                    "Check Windows Camera Privacy Settings or reconnect the camera."
                )
                logger.error(self.error)
                return False, self.error

            self._cap = cap
            self.status = "running"
            self.error = None
            self._last_frame_ts = time.monotonic()
            return True, None

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            if self._cap is None or not self._cap.isOpened():
                return False, None
            ret, frame = self._cap.read()
            if not ret or frame is None:
                return False, None

            now = time.monotonic()
            dt = now - self._last_frame_ts
            if dt > 0:
                inst_fps = 1.0 / dt
                self.fps = round(0.8 * self.fps + 0.2 * inst_fps, 1) if self.fps else round(inst_fps, 1)
            self._last_frame_ts = now
            return True, frame

    def release(self) -> None:
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                    logger.info("Webcam released")
                except Exception as exc:
                    logger.warning("Error releasing webcam: %s", exc)
                self._cap = None
            self.status = "stopped"
            self.fps = 0.0

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._cap is not None and self._cap.isOpened() and self.status == "running"
