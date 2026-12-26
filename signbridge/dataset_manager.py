"""Expandable ISL dataset management: labels, sequence storage, and validation."""

from __future__ import annotations

import json
import logging
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from config import DATASET_DIR, FEATURE_DIM, SEQUENCE_LENGTH

logger = logging.getLogger(__name__)

_LABEL_RE = re.compile(r"^[A-Z0-9_]{2,40}$")


def sanitize_label(raw: str) -> str:
    """Normalize a user-provided sign label to safe uppercase SNAKE_CASE."""
    cleaned = re.sub(r"[^A-Za-z0-9_ ]+", "", (raw or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned).upper().strip("_")
    if not _LABEL_RE.match(cleaned):
        raise ValueError(
            "Label must be 2–40 characters using letters, numbers, spaces, or underscores."
        )
    return cleaned


class DatasetManager:
    """Manages webcam-recorded landmark sequences under dataset/<LABEL>/<seq_id>/<frame>.npy."""

    def __init__(self, dataset_dir: Path = DATASET_DIR) -> None:
        self.dataset_dir = Path(dataset_dir)

    def ensure_dir(self) -> None:
        self.dataset_dir.mkdir(parents=True, exist_ok=True)

    def list_labels(self) -> list[dict[str, Any]]:
        if not self.dataset_dir.exists():
            return []
        items: list[dict[str, Any]] = []
        for entry in sorted(self.dataset_dir.iterdir()):
            if not entry.is_dir():
                continue
            seqs = self._list_sequence_dirs(entry)
            valid_seqs = 0
            for seq_dir in seqs:
                npy_files = list(seq_dir.glob("*.npy"))
                if len(npy_files) == SEQUENCE_LENGTH:
                    valid_seqs += 1
            meta_file = entry / "meta.json"
            meta = {}
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            items.append(
                {
                    "label": entry.name,
                    "sequence_count": len(seqs),
                    "valid_sequences": valid_seqs,
                    "extractor_mode": meta.get("extractor_mode", "per_hand_v2"),
                    "updated_at": meta.get("updated_at"),
                }
            )
        return items

    def _list_sequence_dirs(self, label_dir: Path) -> list[Path]:
        dirs = [p for p in label_dir.iterdir() if p.is_dir()]
        return sorted(dirs, key=lambda p: (int(p.name) if p.name.isdigit() else 999999, p.name))

    def create_label(self, raw_label: str, extractor_mode: str = "per_hand_v2") -> dict[str, Any]:
        label = sanitize_label(raw_label)
        self.ensure_dir()
        label_dir = self.dataset_dir / label
        label_dir.mkdir(parents=True, exist_ok=True)
        meta_file = label_dir / "meta.json"
        if not meta_file.exists():
            meta = {
                "label": label,
                "extractor_mode": extractor_mode,
                "sequence_length": SEQUENCE_LENGTH,
                "feature_dim": FEATURE_DIM,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {"label": label, "path": str(label_dir)}

    def delete_label(self, raw_label: str) -> bool:
        label = sanitize_label(raw_label)
        label_dir = self.dataset_dir / label
        if not label_dir.exists():
            return False
        shutil.rmtree(label_dir)
        logger.info("Deleted dataset label folder: %s", label)
        return True

    def save_sequence(
        self,
        raw_label: str,
        frames: list[np.ndarray],
        extractor_mode: str = "per_hand_v2",
    ) -> dict[str, Any]:
        """Validate and save one recorded landmark sequence."""
        label = sanitize_label(raw_label)
        if len(frames) != SEQUENCE_LENGTH:
            raise ValueError(f"Expected {SEQUENCE_LENGTH} frames, got {len(frames)}.")

        arr = np.asarray(frames, dtype=np.float32)
        if arr.shape != (SEQUENCE_LENGTH, FEATURE_DIM):
            raise ValueError(f"Expected shape ({SEQUENCE_LENGTH}, {FEATURE_DIM}), got {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Recorded sequence contains NaN or Inf values.")

        non_zero_frames = int(np.sum(np.any(np.abs(arr) > 1e-6, axis=1)))
        if label != "NO_SIGN" and non_zero_frames < max(5, SEQUENCE_LENGTH // 3):
            raise ValueError(
                f"Too few frames with detected hands ({non_zero_frames}/{SEQUENCE_LENGTH}). "
                "Keep your hands clearly visible and try recording again."
            )

        self.create_label(label, extractor_mode=extractor_mode)
        label_dir = self.dataset_dir / label
        existing_indices = [
            int(p.name) for p in label_dir.iterdir() if p.is_dir() and p.name.isdigit()
        ]
        next_idx = (max(existing_indices) + 1) if existing_indices else 0
        seq_dir = label_dir / str(next_idx)
        seq_dir.mkdir(parents=True, exist_ok=True)

        for i in range(SEQUENCE_LENGTH):
            np.save(seq_dir / f"{i:02d}.npy", arr[i])

        # Update metadata timestamp
        meta_file = label_dir / "meta.json"
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        except Exception:
            meta = {}
        meta["extractor_mode"] = extractor_mode
        meta["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        logger.info("Saved sequence %s/%s (%d non-zero frames)", label, next_idx, non_zero_frames)
        return {
            "label": label,
            "sequence_id": next_idx,
            "non_zero_frames": non_zero_frames,
            "path": str(seq_dir),
        }

    def validate(self) -> dict[str, Any]:
        """Validate all recorded sequences and report health issues and training readiness."""
        if not self.dataset_dir.exists():
            return {
                "ready_to_train": False,
                "dataset_exists": False,
                "total_classes": 0,
                "total_valid_sequences": 0,
                "total_invalid_sequences": 0,
                "classes": [],
                "issues": [
                    "No dataset/ directory found yet. The original GestureTalk model runs without it; "
                    "record sequences in the Studio to train expanded vocabulary versions."
                ],
            }

        classes: list[dict[str, Any]] = []
        issues: list[str] = []
        total_valid = 0
        total_invalid = 0
        min_recommended = 10

        for label_dir in sorted(self.dataset_dir.iterdir()):
            if not label_dir.is_dir():
                continue
            valid = 0
            invalid = 0
            empty_seq = 0
            for seq_dir in self._list_sequence_dirs(label_dir):
                npy_files = sorted(seq_dir.glob("*.npy"))
                if len(npy_files) != SEQUENCE_LENGTH:
                    invalid += 1
                    continue
                ok = True
                non_zero = 0
                for nf in npy_files:
                    try:
                        data = np.load(nf, allow_pickle=False)
                        if data.shape != (FEATURE_DIM,) or not np.all(np.isfinite(data)):
                            ok = False
                            break
                        if np.any(np.abs(data) > 1e-6):
                            non_zero += 1
                    except Exception:
                        ok = False
                        break
                if not ok:
                    invalid += 1
                else:
                    if non_zero == 0 and label_dir.name != "NO_SIGN":
                        empty_seq += 1
                    valid += 1

            total_valid += valid
            total_invalid += invalid
            if valid < min_recommended:
                issues.append(
                    f"Class '{label_dir.name}' has only {valid} valid sequence(s) "
                    f"(recommend at least {min_recommended}, ideally 30+)."
                )
            if empty_seq:
                issues.append(
                    f"Class '{label_dir.name}' has {empty_seq} all-zero sequence(s) with no hands detected."
                )
            if invalid:
                issues.append(
                    f"Class '{label_dir.name}' has {invalid} malformed sequence(s)."
                )
            classes.append(
                {
                    "label": label_dir.name,
                    "valid_sequences": valid,
                    "invalid_sequences": invalid,
                    "empty_sequences": empty_seq,
                }
            )

        ready = len(classes) >= 2 and all(c["valid_sequences"] >= 2 for c in classes)
        if len(classes) < 2:
            issues.append("At least 2 gesture classes are required to train a classifier.")

        return {
            "ready_to_train": ready,
            "dataset_exists": True,
            "total_classes": len(classes),
            "total_valid_sequences": total_valid,
            "total_invalid_sequences": total_invalid,
            "classes": classes,
            "issues": issues,
        }

    def load_arrays(self) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Load all valid sequences as (X, y, sorted_labels)."""
        if not self.dataset_dir.exists():
            raise FileNotFoundError("Dataset directory does not exist yet.")

        X_list: list[np.ndarray] = []
        y_list: list[int] = []
        labels: list[str] = []

        for label_dir in sorted(self.dataset_dir.iterdir()):
            if not label_dir.is_dir():
                continue
            seq_arrays: list[np.ndarray] = []
            for seq_dir in self._list_sequence_dirs(label_dir):
                npy_files = sorted(seq_dir.glob("*.npy"))
                if len(npy_files) != SEQUENCE_LENGTH:
                    continue
                frames = []
                valid = True
                for nf in npy_files:
                    try:
                        data = np.load(nf, allow_pickle=False).astype(np.float32)
                        if data.shape != (FEATURE_DIM,) or not np.all(np.isfinite(data)):
                            valid = False
                            break
                        frames.append(data)
                    except Exception:
                        valid = False
                        break
                if valid and len(frames) == SEQUENCE_LENGTH:
                    seq_arrays.append(np.stack(frames, axis=0))

            if seq_arrays:
                class_idx = len(labels)
                labels.append(label_dir.name)
                X_list.extend(seq_arrays)
                y_list.extend([class_idx] * len(seq_arrays))

        if len(labels) < 2:
            raise ValueError("Need at least 2 classes with valid sequences to train.")

        X = np.stack(X_list, axis=0).astype(np.float32)
        y = np.asarray(y_list, dtype=np.int32)
        return X, y, labels
