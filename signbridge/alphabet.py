"""ISL Fingerspelling (A-Z / 0-9) single-frame landmark classifier & dataset tools.

Honest design:
- Never fabricates predictions or ships an unverified model.
- Supports training a real Keras MLP in seconds from either:
  1. Webcam-captured single-frame hand landmarks in ISL Studio (A-Z quick collector), OR
  2. A public ISL keypoint CSV (e.g. Kaggle ISL landmark CSV: label + 42 normalized x,y coords).
- Uses wrist-centered, max-abs normalized 2D coordinates (42 features) — super fast (<1 ms/call)
  and compatible with MediaPipe Hands 0.10.18.
"""

from __future__ import annotations

import csv
import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from config import BASE_DIR, MODELS_DIR
from signbridge.trainer import compute_metrics, stratified_split

logger = logging.getLogger(__name__)

ALPHABET_DIR = MODELS_DIR / "alphabet"
ALPHABET_MODEL_PATH = ALPHABET_DIR / "isl_alphabet_model.keras"
ALPHABET_LABELS_PATH = ALPHABET_DIR / "alphabet_labels.npy"
ALPHABET_REPORT_PATH = ALPHABET_DIR / "evaluation.json"
ALPHABET_DATA_PATH = BASE_DIR / "datasets" / "alphabet_samples.csv"
ALPHABET_FEATURE_DIM = 42  # 21 landmarks * (x, y)

DEFAULT_ALPHABET_LABELS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]


@dataclass
class AlphabetPrediction:
    label: str | None = None
    raw_label: str | None = None
    confidence: float = 0.0
    raw_confidence: float = 0.0
    top_k: list[dict[str, Any]] | None = None


def extract_alphabet_features(raw_results: Any) -> tuple[np.ndarray | None, bool]:
    """Extract 42 wrist-centered, max-abs-normalized 2D coords from the primary detected hand."""
    if raw_results is None or not raw_results.multi_hand_landmarks:
        return None, False

    hand_lms = raw_results.multi_hand_landmarks[0]
    coords = np.array([[lm.x, lm.y] for lm in hand_lms.landmark], dtype=np.float32)
    coords = coords - coords[0]  # relative to wrist
    flat = coords.reshape(-1)
    max_val = float(np.max(np.abs(flat)))
    if max_val < 1e-6 or not np.isfinite(max_val):
        return None, False
    return (flat / max_val).astype(np.float32), True


class AlphabetRecognizer:
    """Fast single-frame ISL A-Z / digit classifier with stabilization."""

    def __init__(self, confidence_threshold: float = 0.60, vote_window: int = 5) -> None:
        self._lock = threading.Lock()
        self.model = None
        self._fast_infer = None
        self.labels: list[str] = []
        self.loaded: bool = False
        self.error: str | None = None
        self.metrics: dict[str, Any] = {}
        self.confidence_threshold = confidence_threshold
        self._prob_history: deque[np.ndarray] = deque(maxlen=4)
        self._vote_queue: deque[str] = deque(maxlen=vote_window)

    def load(self) -> tuple[bool, str | None]:
        with self._lock:
            self.loaded = False
            self.error = None
            if not ALPHABET_MODEL_PATH.exists() or not ALPHABET_LABELS_PATH.exists():
                self.error = (
                    "No ISL A–Z alphabet model is trained yet. Open ISL Studio → "
                    "Alphabet (A–Z) to capture samples or import a CSV dataset."
                )
                return False, self.error
            try:
                import tensorflow as tf

                labels = [str(x).strip() for x in np.load(str(ALPHABET_LABELS_PATH), allow_pickle=False).tolist()]
                model = tf.keras.models.load_model(str(ALPHABET_MODEL_PATH), compile=False)
                if int(model.input_shape[-1]) != ALPHABET_FEATURE_DIM:
                    raise ValueError(f"Expected {ALPHABET_FEATURE_DIM} input features, got {model.input_shape[-1]}")
                if int(model.output_shape[-1]) != len(labels):
                    raise ValueError("Alphabet model output count does not match labels.")

                spec = tf.TensorSpec(shape=(1, ALPHABET_FEATURE_DIM), dtype=tf.float32)

                @tf.function(input_signature=[spec], reduce_retracing=True)
                def _infer(x):
                    return model(x, training=False)

                _ = _infer(tf.zeros((1, ALPHABET_FEATURE_DIM), dtype=tf.float32))
                self.model = model
                self._fast_infer = _infer
                self.labels = labels
                self.loaded = True
                if ALPHABET_REPORT_PATH.exists():
                    try:
                        self.metrics = json.loads(ALPHABET_REPORT_PATH.read_text(encoding="utf-8"))
                    except Exception:
                        self.metrics = {}
                self._prob_history.clear()
                self._vote_queue.clear()
                logger.info("Loaded ISL alphabet model: %d classes (%s)", len(labels), ",".join(labels))
                return True, None
            except Exception as exc:
                self.error = f"Failed to load alphabet model: {exc}"
                logger.exception(self.error)
                return False, self.error

    def reset(self) -> None:
        with self._lock:
            self._prob_history.clear()
            self._vote_queue.clear()

    def predict(self, features: np.ndarray | None, has_hands: bool) -> AlphabetPrediction:
        with self._lock:
            if not self.loaded or self._fast_infer is None or not has_hands or features is None:
                self._prob_history.clear()
                self._vote_queue.clear()
                return AlphabetPrediction(top_k=[])

            batch = np.expand_dims(np.nan_to_num(features.astype(np.float32)), axis=0)
            probs = self._fast_infer(batch).numpy()[0]
            self._prob_history.append(probs)
            avg_probs = np.mean(np.stack(self._prob_history, axis=0), axis=0)

            top_idx = np.argsort(avg_probs)[::-1][:3]
            top_k = [
                {"label": self.labels[int(i)], "confidence": round(float(avg_probs[int(i)]) * 100.0, 1)}
                for i in top_idx
            ]
            best_idx = int(top_idx[0])
            best_label = self.labels[best_idx]
            best_conf = float(avg_probs[best_idx])

            self._vote_queue.append(best_label)
            if len(self._vote_queue) >= 3:
                counts: dict[str, int] = {}
                for lbl in self._vote_queue:
                    counts[lbl] = counts.get(lbl, 0) + 1
                voted_label = max(counts, key=lambda k: counts[k])
                voted_conf = float(avg_probs[self.labels.index(voted_label)])
            else:
                voted_label = best_label
                voted_conf = best_conf

            ok = voted_conf >= self.confidence_threshold
            return AlphabetPrediction(
                label=voted_label if ok else None,
                raw_label=best_label,
                confidence=round(voted_conf * 100.0, 1) if ok else round(best_conf * 100.0, 1),
                raw_confidence=round(best_conf * 100.0, 1),
                top_k=top_k,
            )

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "loaded": self.loaded,
                "error": self.error,
                "num_classes": len(self.labels),
                "labels": list(self.labels),
                "accuracy": self.metrics.get("accuracy"),
            }


class AlphabetDatasetManager:
    """Stores single-frame 42-feature ISL alphabet samples and trains a real Keras MLP."""

    def __init__(self, csv_path: Path = ALPHABET_DATA_PATH) -> None:
        self.csv_path = Path(csv_path)
        self._lock = threading.Lock()

    def append_sample(self, label: str, features: np.ndarray) -> int:
        clean_label = label.strip().upper()
        if not clean_label or len(clean_label) > 4 or not clean_label.isalnum():
            raise ValueError("Alphabet label must be 1–4 alphanumeric characters (e.g. A, B, 5).")
        if features.shape != (ALPHABET_FEATURE_DIM,) or not np.all(np.isfinite(features)):
            raise ValueError(f"Expected {ALPHABET_FEATURE_DIM} finite features.")

        with self._lock:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            with self.csv_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([clean_label, *[round(float(v), 6) for v in features.tolist()]])
        return self.counts().get(clean_label, 1)

    def counts(self) -> dict[str, int]:
        if not self.csv_path.exists():
            return {}
        out: dict[str, int] = {}
        with self._lock:
            with self.csv_path.open("r", encoding="utf-8") as f:
                for row in csv.reader(f):
                    if len(row) == ALPHABET_FEATURE_DIM + 1:
                        lbl = row[0].strip().upper()
                        out[lbl] = out.get(lbl, 0) + 1
        return dict(sorted(out.items()))

    def load_arrays(self, csv_path: Path | None = None) -> tuple[np.ndarray, np.ndarray, list[str]]:
        target = Path(csv_path) if csv_path else self.csv_path
        if not target.exists():
            raise FileNotFoundError(f"Alphabet dataset not found: {target}")

        raw_X: list[list[float]] = []
        raw_labels: list[str] = []
        with target.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) != ALPHABET_FEATURE_DIM + 1:
                    continue
                lbl = row[0].strip().upper()
                try:
                    vals = [float(x) for x in row[1:]]
                except ValueError:
                    continue  # skip header row if present
                if not np.all(np.isfinite(vals)):
                    continue
                raw_labels.append(lbl)
                raw_X.append(vals)

        labels = sorted(set(raw_labels))
        if len(labels) < 2:
            raise ValueError("Need at least 2 distinct letter classes with samples to train.")
        label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
        X = np.asarray(raw_X, dtype=np.float32)
        y = np.asarray([label_to_idx[lbl] for lbl in raw_labels], dtype=np.int32)
        return X, y, labels

    def train(self, epochs: int = 35, batch_size: int = 32) -> dict[str, Any]:
        X, y, labels = self.load_arrays()
        n_classes = len(labels)
        X_train, X_test, y_train, y_test = stratified_split(X, y, test_ratio=0.2)

        import tensorflow as tf
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.layers import Dense, Dropout, Input
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.utils import to_categorical

        model = Sequential(
            [
                Input(shape=(ALPHABET_FEATURE_DIM,)),
                Dense(128, activation="relu"),
                Dropout(0.25),
                Dense(64, activation="relu"),
                Dropout(0.15),
                Dense(n_classes, activation="softmax"),
            ]
        )
        model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
        model.fit(
            X_train,
            to_categorical(y_train, n_classes),
            validation_data=(X_test, to_categorical(y_test, n_classes)),
            epochs=max(5, min(120, int(epochs))),
            batch_size=min(max(4, int(batch_size)), max(1, len(X_train))),
            callbacks=[EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True)],
            verbose=0,
        )

        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
        metrics = compute_metrics(y_test, y_pred, labels)
        metrics["total_samples"] = int(len(X))
        metrics["trained_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")

        ALPHABET_DIR.mkdir(parents=True, exist_ok=True)
        model.save(str(ALPHABET_MODEL_PATH))
        np.save(str(ALPHABET_LABELS_PATH), np.asarray(labels))
        ALPHABET_REPORT_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        logger.info("Trained ISL alphabet model: %d classes, val_acc=%.2f%%", n_classes, metrics["accuracy"])
        return metrics
