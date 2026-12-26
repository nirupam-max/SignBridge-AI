"""Versioned ISL LSTM training & evaluation pipeline (no scikit-learn required)."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from config import FEATURE_DIM, MODELS_DIR, SEQUENCE_LENGTH
from signbridge.dataset_manager import DatasetManager
from signbridge.recognizer import ModelRegistry

logger = logging.getLogger(__name__)


def stratified_split(
    X: np.ndarray, y: np.ndarray, test_ratio: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy stratified train/test split (avoids hard dependency on scikit-learn)."""
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    test_idx: list[int] = []

    for cls in np.unique(y):
        indices = np.where(y == cls)[0].copy()
        rng.shuffle(indices)
        if len(indices) < 2:
            train_idx.extend(indices.tolist())
            continue
        n_test = max(1, int(round(len(indices) * test_ratio)))
        n_test = min(n_test, len(indices) - 1)
        test_idx.extend(indices[:n_test].tolist())
        train_idx.extend(indices[n_test:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]
) -> dict[str, Any]:
    """Compute accuracy, per-class precision/recall/F1, and confusion matrix in NumPy."""
    n_classes = len(labels)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        cm[int(t), int(p)] += 1

    accuracy = float(np.mean(y_true == y_pred)) if len(y_true) else 0.0
    per_class: list[dict[str, Any]] = []
    precisions, recalls, f1s = [], [], []

    for i, name in enumerate(labels):
        tp = float(cm[i, i])
        fp = float(np.sum(cm[:, i]) - tp)
        fn = float(np.sum(cm[i, :]) - tp)
        support = int(np.sum(cm[i, :]))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        per_class.append(
            {
                "label": name,
                "precision": round(prec * 100.0, 2),
                "recall": round(rec * 100.0, 2),
                "f1": round(f1 * 100.0, 2),
                "support": support,
            }
        )

    return {
        "accuracy": round(accuracy * 100.0, 2),
        "macro_precision": round(float(np.mean(precisions)) * 100.0, 2) if precisions else 0.0,
        "macro_recall": round(float(np.mean(recalls)) * 100.0, 2) if recalls else 0.0,
        "macro_f1": round(float(np.mean(f1s)) * 100.0, 2) if f1s else 0.0,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": labels,
    }


class TrainingJobManager:
    """Runs LSTM training in a background thread and registers versioned models safely."""

    def __init__(self, dataset_manager: DatasetManager, registry: ModelRegistry) -> None:
        self.dataset_manager = dataset_manager
        self.registry = registry
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.state: dict[str, Any] = {
            "status": "idle",  # idle | running | completed | failed
            "progress": 0,
            "message": "Ready",
            "current_epoch": 0,
            "total_epochs": 0,
            "model_id": None,
            "metrics": None,
            "error": None,
        }

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.state)

    def start_training(
        self,
        model_name: str = "SignBridge Custom LSTM",
        epochs: int = 40,
        batch_size: int = 16,
        extractor_mode: str = "per_hand_v2",
    ) -> tuple[bool, str]:
        with self._lock:
            if self.state["status"] == "running":
                return False, "A training job is already running."

            validation = self.dataset_manager.validate()
            if not validation["ready_to_train"]:
                return False, "Dataset is not ready: " + " ".join(validation["issues"])

            epochs = max(5, min(150, int(epochs)))
            batch_size = max(4, min(64, int(batch_size)))
            self.state = {
                "status": "running",
                "progress": 2,
                "message": "Loading and validating dataset...",
                "current_epoch": 0,
                "total_epochs": epochs,
                "model_id": None,
                "metrics": None,
                "error": None,
            }

        self._thread = threading.Thread(
            target=self._run_job,
            args=(model_name, epochs, batch_size, extractor_mode),
            daemon=True,
        )
        self._thread.start()
        return True, "Training started in background."

    def _update(self, **kwargs: Any) -> None:
        with self._lock:
            self.state.update(kwargs)

    def _run_job(
        self, model_name: str, epochs: int, batch_size: int, extractor_mode: str
    ) -> None:
        try:
            X, y, labels = self.dataset_manager.load_arrays()
            num_classes = len(labels)
            X_train, X_test, y_train, y_test = stratified_split(X, y, test_ratio=0.2)

            import tensorflow as tf
            from tensorflow.keras.callbacks import Callback, EarlyStopping
            from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Input, LSTM
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.utils import to_categorical

            y_train_cat = to_categorical(y_train, num_classes=num_classes)
            y_test_cat = to_categorical(y_test, num_classes=num_classes)

            model = Sequential(
                [
                    Input(shape=(SEQUENCE_LENGTH, FEATURE_DIM)),
                    LSTM(128, return_sequences=True),
                    BatchNormalization(),
                    Dropout(0.3),
                    LSTM(128),
                    BatchNormalization(),
                    Dropout(0.3),
                    Dense(128, activation="relu"),
                    Dense(num_classes, activation="softmax"),
                ]
            )
            model.compile(
                optimizer="adam",
                loss="categorical_crossentropy",
                metrics=["accuracy"],
            )

            job_ref = self

            class ProgressCallback(Callback):
                def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
                    logs = logs or {}
                    pct = min(90, int(10 + ((epoch + 1) / epochs) * 80))
                    acc = float(logs.get("accuracy", 0.0)) * 100.0
                    val_acc = float(logs.get("val_accuracy", 0.0)) * 100.0
                    job_ref._update(
                        progress=pct,
                        current_epoch=epoch + 1,
                        message=(
                            f"Epoch {epoch + 1}/{epochs} — "
                            f"acc: {acc:.1f}%, val_acc: {val_acc:.1f}%"
                        ),
                    )

            callbacks = [
                EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
                ProgressCallback(),
            ]

            model.fit(
                X_train,
                y_train_cat,
                validation_data=(X_test, y_test_cat),
                epochs=epochs,
                batch_size=min(batch_size, max(1, len(X_train))),
                callbacks=callbacks,
                verbose=0,
            )

            self._update(progress=93, message="Evaluating model and saving version...")

            y_pred_prob = model.predict(X_test, verbose=0)
            y_pred = np.argmax(y_pred_prob, axis=1)
            metrics = compute_metrics(y_test, y_pred, labels)

            stamp = time.strftime("%Y%m%d_%H%M%S")
            model_id = f"v2_{stamp}"
            out_dir = Path(MODELS_DIR) / model_id
            out_dir.mkdir(parents=True, exist_ok=True)
            model_path = out_dir / "isl_lstm_model.keras"
            labels_path = out_dir / "labels.npy"
            report_path = out_dir / "evaluation.json"

            model.save(str(model_path))
            np.save(str(labels_path), np.asarray(labels))
            report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

            entry = {
                "id": model_id,
                "name": f"{model_name} ({num_classes} classes)",
                "model_path": str(model_path),
                "labels_path": str(labels_path),
                "report_path": str(report_path),
                "sequence_length": SEQUENCE_LENGTH,
                "feature_dim": FEATURE_DIM,
                "extractor_mode": extractor_mode,
                "num_classes": num_classes,
                "notes": f"Trained on {len(X)} sequences across {num_classes} classes.",
                "metrics": {
                    "val_accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                },
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "is_legacy": False,
            }
            self.registry.register_model(entry, set_active=False)

            self._update(
                status="completed",
                progress=100,
                message=f"Training complete! Validation accuracy: {metrics['accuracy']}%",
                model_id=model_id,
                metrics=metrics,
            )
            logger.info("Trained and registered model %s (val_acc=%.2f%%)", model_id, metrics["accuracy"])
        except Exception as exc:
            logger.exception("Training job failed")
            self._update(
                status="failed",
                error=str(exc),
                message=f"Training failed: {exc}",
            )
