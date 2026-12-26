"""Keras LSTM gesture recognition with model versioning and prediction stabilization."""

from __future__ import annotations

import json
import logging
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from config import (
    DEFAULT_CONF_THRESHOLD,
    FEATURE_DIM,
    LEGACY_LABELS_CSV_PATH,
    LEGACY_LABELS_NPY_PATH,
    LEGACY_MODEL_PATH,
    MODELS_DIR,
    MODELS_REGISTRY_PATH,
    NO_SIGN_LABEL,
    SEQUENCE_LENGTH,
)

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Stabilized inference result for the latest frame window."""

    raw_label: str | None = None
    raw_confidence: float = 0.0
    label: str | None = None  # Accepted stabilized sign (None if below threshold or NO_SIGN)
    confidence: float = 0.0  # 0..100 percentage
    top_k: list[dict[str, Any]] | None = None
    buffer_fill: int = 0
    buffer_size: int = SEQUENCE_LENGTH
    is_no_sign: bool = True


class ModelRegistry:
    """Manages legacy and newly trained model versions without overwriting legacy assets."""

    def __init__(self, registry_path: Path = MODELS_REGISTRY_PATH) -> None:
        self.registry_path = registry_path
        self._ensure_registry()

    def _default_legacy_entry(self) -> dict[str, Any]:
        return {
            "id": "v1.0-legacy",
            "name": "GestureTalk Legacy LSTM (27 ISL signs + NO_SIGN)",
            "model_path": str(LEGACY_MODEL_PATH),
            "labels_path": str(LEGACY_LABELS_NPY_PATH),
            "sequence_length": SEQUENCE_LENGTH,
            "feature_dim": FEATURE_DIM,
            "extractor_mode": "legacy_v1",
            "num_classes": 28,
            "notes": (
                "Original trained GestureTalk model. Labels loaded from labels.npy "
                "(alphabetical order matching train_lstm_model.py, NOT labels.csv)."
            ),
            "metrics": {"reported_val_accuracy": 95.48},
            "created_at": "legacy",
            "is_legacy": True,
        }

    def _ensure_registry(self) -> None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        if not self.registry_path.exists():
            data = {"active_model_id": "v1.0-legacy", "models": [self._default_legacy_entry()]}
            self.registry_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load(self) -> dict[str, Any]:
        self._ensure_registry()
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
            if "models" not in data or not isinstance(data["models"], list):
                raise ValueError("Invalid registry format")
            return data
        except Exception as exc:
            logger.warning("Resetting corrupted model registry: %s", exc)
            data = {"active_model_id": "v1.0-legacy", "models": [self._default_legacy_entry()]}
            self.registry_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            return data

    def save(self, data: dict[str, Any]) -> None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def list_models(self) -> list[dict[str, Any]]:
        return list(self.load().get("models", []))

    def get_active_entry(self) -> dict[str, Any]:
        data = self.load()
        active_id = data.get("active_model_id")
        for entry in data.get("models", []):
            if entry.get("id") == active_id:
                return entry
        if data.get("models"):
            return data["models"][0]
        return self._default_legacy_entry()

    def set_active(self, model_id: str) -> dict[str, Any]:
        data = self.load()
        for entry in data["models"]:
            if entry.get("id") == model_id:
                data["active_model_id"] = model_id
                self.save(data)
                return entry
        raise KeyError(f"Model version '{model_id}' not found")

    def register_model(self, entry: dict[str, Any], set_active: bool = False) -> dict[str, Any]:
        data = self.load()
        data["models"] = [m for m in data["models"] if m.get("id") != entry.get("id")]
        data["models"].append(entry)
        if set_active:
            data["active_model_id"] = entry["id"]
        self.save(data)
        return entry


class GestureRecognizer:
    """Loads an ISL Keras LSTM model and runs stabilized sequence inference."""

    def __init__(
        self,
        registry: ModelRegistry | None = None,
        confidence_threshold: float = DEFAULT_CONF_THRESHOLD,
        prob_window: int = 4,
        vote_window: int = 5,
    ) -> None:
        self.registry = registry or ModelRegistry()
        self.confidence_threshold = confidence_threshold
        self._lock = threading.Lock()

        self.model = None
        self._fast_infer = None
        self.labels: list[str] = []
        self.active_meta: dict[str, Any] = {}
        self.sequence_length: int = SEQUENCE_LENGTH
        self.feature_dim: int = FEATURE_DIM
        self.extractor_mode: str = "legacy_v1"
        self.loaded: bool = False
        self.error: str | None = None
        self.label_warning: str | None = None

        self._sequence: deque[np.ndarray] = deque(maxlen=SEQUENCE_LENGTH)
        self._prob_history: deque[np.ndarray] = deque(maxlen=prob_window)
        self._vote_queue: deque[str] = deque(maxlen=vote_window)

    def load_active_model(self) -> tuple[bool, str | None]:
        entry = self.registry.get_active_entry()
        return self.load_model_entry(entry)

    def load_model_entry(self, entry: dict[str, Any]) -> tuple[bool, str | None]:
        with self._lock:
            self.loaded = False
            self.error = None
            self.label_warning = None

            model_path = Path(entry["model_path"])
            labels_path = Path(entry["labels_path"])

            if not model_path.exists():
                self.error = f"Model file not found: {model_path}"
                logger.error(self.error)
                return False, self.error

            if not labels_path.exists():
                self.error = f"Labels file not found: {labels_path}"
                logger.error(self.error)
                return False, self.error

            try:
                loaded_labels = self._load_labels(labels_path)
                if not loaded_labels:
                    raise ValueError("Labels file is empty")

                import tensorflow as tf

                model = tf.keras.models.load_model(str(model_path), compile=False)

                input_shape = model.input_shape
                output_shape = model.output_shape
                seq_len = int(input_shape[1])
                feat_dim = int(input_shape[2])
                num_out = int(output_shape[-1])

                if num_out != len(loaded_labels):
                    raise ValueError(
                        f"Label mismatch: model outputs {num_out} classes, "
                        f"but {labels_path.name} has {len(loaded_labels)} labels."
                    )

                # Warn if legacy labels.csv disagrees with labels.npy (informational, non-fatal)
                if entry.get("is_legacy") and LEGACY_LABELS_CSV_PATH.exists():
                    self._check_legacy_csv_mismatch(loaded_labels)

                # Compile a static @tf.function graph (measured 23x faster than eager CPU call:
                # 83.4 ms -> 3.5 ms per inference on this machine!)
                input_spec = tf.TensorSpec(shape=(1, seq_len, feat_dim), dtype=tf.float32)

                @tf.function(input_signature=[input_spec], reduce_retracing=True)
                def _infer(batch_tensor):
                    return model(batch_tensor, training=False)

                # Warm up compiled graph once so first live webcam frame has zero stutter
                dummy = tf.zeros((1, seq_len, feat_dim), dtype=tf.float32)
                _ = _infer(dummy)

                self.model = model
                self._fast_infer = _infer
                self.labels = loaded_labels
                self.active_meta = dict(entry)
                self.sequence_length = seq_len
                self.feature_dim = feat_dim
                self.extractor_mode = entry.get("extractor_mode", "legacy_v1")
                self._sequence = deque(maxlen=seq_len)
                self._prob_history.clear()
                self._vote_queue.clear()
                self.loaded = True
                self.error = None

                logger.info(
                    "Loaded model %s | input=(None,%d,%d) | classes=%d | extractor=%s",
                    entry.get("id"),
                    seq_len,
                    feat_dim,
                    len(loaded_labels),
                    self.extractor_mode,
                )
                return True, None
            except Exception as exc:
                self.error = f"Failed to load model '{entry.get('id')}': {exc}"
                logger.exception(self.error)
                return False, self.error

    def _load_labels(self, labels_path: Path) -> list[str]:
        if labels_path.suffix.lower() == ".npy":
            arr = np.load(str(labels_path), allow_pickle=False)
            return [str(x).strip() for x in arr.tolist()]
        if labels_path.suffix.lower() == ".json":
            data = json.loads(labels_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [str(x).strip() for x in data]
            raise ValueError("JSON labels file must be a list of strings")
        raise ValueError(f"Unsupported labels format: {labels_path.suffix}")

    def _check_legacy_csv_mismatch(self, npy_labels: list[str]) -> None:
        try:
            lines = [
                ln.strip()
                for ln in LEGACY_LABELS_CSV_PATH.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            csv_labels = [ln.split(",", 1)[1].strip() for ln in lines[1:] if "," in ln]
            if csv_labels and csv_labels != npy_labels:
                self.label_warning = (
                    "Note: labels.csv ordering differs from labels.npy. "
                    "SignBridge AI uses labels.npy (alphabetical) to match train_lstm_model.py."
                )
                logger.warning(self.label_warning)
        except Exception:
            pass

    def reset_buffers(self) -> None:
        with self._lock:
            self._sequence.clear()
            self._prob_history.clear()
            self._vote_queue.clear()

    def set_confidence_threshold(self, threshold: float) -> float:
        clamped = max(0.25, min(0.95, float(threshold)))
        with self._lock:
            self.confidence_threshold = clamped
        return clamped

    def get_vocabulary(self) -> list[str]:
        with self._lock:
            return [lbl for lbl in self.labels if lbl != NO_SIGN_LABEL]

    def push_features_and_predict(
        self, features: np.ndarray, has_hands: bool = True
    ) -> PredictionResult:
        """Append one frame's features to the sequence window and return a stabilized prediction."""
        with self._lock:
            if not self.loaded or self.model is None:
                return PredictionResult(buffer_fill=0, buffer_size=self.sequence_length)

            if features.shape[0] != self.feature_dim:
                logger.warning(
                    "Skipping frame with feature dim %s (expected %s)",
                    features.shape[0],
                    self.feature_dim,
                )
                return PredictionResult(
                    buffer_fill=len(self._sequence), buffer_size=self.sequence_length
                )

            # Sanitize NaN/Inf defensively
            clean = np.nan_to_num(features.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            self._sequence.append(clean)

            if not has_hands:
                # Gradually clear stale gesture probabilities when hands leave frame
                self._prob_history.clear()
                self._vote_queue.clear()
                return PredictionResult(
                    raw_label=NO_SIGN_LABEL,
                    raw_confidence=100.0,
                    label=None,
                    confidence=0.0,
                    top_k=[],
                    buffer_fill=len(self._sequence),
                    buffer_size=self.sequence_length,
                    is_no_sign=True,
                )

            if len(self._sequence) < self.sequence_length:
                return PredictionResult(
                    buffer_fill=len(self._sequence),
                    buffer_size=self.sequence_length,
                    is_no_sign=True,
                )

            batch = np.expand_dims(np.asarray(self._sequence, dtype=np.float32), axis=0)
            if self._fast_infer is not None:
                probs = self._fast_infer(batch).numpy()[0]
            else:
                probs = self.model(batch, training=False).numpy()[0]

            return self._stabilize_probs(probs)

    def _stabilize_probs(self, probs: np.ndarray) -> PredictionResult:
        """Average recent probabilities and majority-vote labels for flicker-free output."""
        self._prob_history.append(probs)
        avg_probs = np.mean(np.stack(self._prob_history, axis=0), axis=0)

        top_indices = np.argsort(avg_probs)[::-1][:3]
        top_k = [
            {"label": self.labels[int(i)], "confidence": round(float(avg_probs[int(i)]) * 100.0, 1)}
            for i in top_indices
        ]

        best_idx = int(top_indices[0])
        best_conf = float(avg_probs[best_idx])
        best_label = self.labels[best_idx]

        self._vote_queue.append(best_label)
        # Majority vote when queue has at least 3 samples
        if len(self._vote_queue) >= 3:
            counts: dict[str, int] = {}
            for lbl in self._vote_queue:
                counts[lbl] = counts.get(lbl, 0) + 1
            voted_label = max(counts, key=lambda k: counts[k])
            # Confidence corresponds to the voted label from the averaged distribution
            voted_idx = self.labels.index(voted_label)
            voted_conf = float(avg_probs[voted_idx])
        else:
            voted_label = best_label
            voted_conf = best_conf

        is_valid = voted_label != NO_SIGN_LABEL and voted_conf >= self.confidence_threshold
        return PredictionResult(
            raw_label=best_label,
            raw_confidence=round(best_conf * 100.0, 1),
            label=voted_label if is_valid else None,
            confidence=round(voted_conf * 100.0, 1) if is_valid else round(best_conf * 100.0, 1),
            top_k=top_k,
            buffer_fill=len(self._sequence),
            buffer_size=self.sequence_length,
            is_no_sign=not is_valid,
        )

    def predict_sequence(self, sequence: np.ndarray) -> dict[str, Any]:
        """Directly classify a (seq_len, feature_dim) array (used by tests & studio eval)."""
        with self._lock:
            if not self.loaded or self.model is None:
                raise RuntimeError(self.error or "Model is not loaded")
            arr = np.asarray(sequence, dtype=np.float32)
            if arr.shape != (self.sequence_length, self.feature_dim):
                raise ValueError(
                    f"Expected shape ({self.sequence_length}, {self.feature_dim}), got {arr.shape}"
                )
            arr_batch = np.expand_dims(arr, axis=0)
            if self._fast_infer is not None:
                probs = self._fast_infer(arr_batch).numpy()[0]
            else:
                probs = self.model(arr_batch, training=False).numpy()[0]
            idx = int(np.argmax(probs))
            return {
                "label": self.labels[idx],
                "confidence": round(float(probs[idx]) * 100.0, 2),
                "all_probs": {self.labels[i]: float(probs[i]) for i in range(len(self.labels))},
            }

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "loaded": self.loaded,
                "error": self.error,
                "label_warning": self.label_warning,
                "model_id": self.active_meta.get("id"),
                "model_name": self.active_meta.get("name"),
                "extractor_mode": self.extractor_mode,
                "sequence_length": self.sequence_length,
                "feature_dim": self.feature_dim,
                "num_classes": len(self.labels),
                "vocabulary_count": len([lbl for lbl in self.labels if lbl != NO_SIGN_LABEL]),
                "vocabulary": [lbl for lbl in self.labels if lbl != NO_SIGN_LABEL],
                "confidence_threshold": self.confidence_threshold,
            }
