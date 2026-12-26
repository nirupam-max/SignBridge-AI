"""Reliable sentence builder with hold gating, duplicate suppression, and transitions."""

from __future__ import annotations

import threading
import time
from typing import Any

from config import (
    DEFAULT_COOLDOWN_FRAMES,
    DEFAULT_HOLD_FRAMES,
    format_sign_for_text,
)


class SentenceBuilder:
    """Converts stabilized frame-level predictions into a clean human-readable sentence.

    Key behaviors:
    - Requires a sign to be held steadily for `hold_frames` consecutive inference steps.
    - Suppresses duplicate additions while the signer keeps holding the same gesture.
    - Releases suppression only after a clear transition (`NO_SIGN` / no hands for
      `cooldown_frames` ticks) OR when switching to a different sign.
    - Supports both Auto-Add (hands-free) and Manual Confirm/Skip modes.
    - Tracks `revision` and `last_word_added_at` so optional auto-speak fires once per
      completed sentence pause and never loops endlessly.
    """

    def __init__(
        self,
        hold_frames: int = DEFAULT_HOLD_FRAMES,
        cooldown_frames: int = DEFAULT_COOLDOWN_FRAMES,
        auto_add: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self.hold_frames = max(2, int(hold_frames))
        self.cooldown_frames = max(2, int(cooldown_frames))
        self.auto_add = bool(auto_add)

        self.words: list[str] = []
        self.raw_glosses: list[str] = []
        self.custom_sentence_override: str | None = None

        self.current_candidate: str | None = None
        self.hold_counter: int = 0
        self.pending_word: str | None = None

        self.last_committed_label: str | None = None
        self.awaiting_transition: bool = False
        self.no_sign_counter: int = 0

        self.revision: int = 0
        self.last_spoken_revision: int = 0
        self.last_word_added_at: float | None = None
        self.recognition_status: str = "idle"  # idle | detecting | held | cooldown | confirmed

    def update(self, stable_label: str | None, has_hands: bool = True) -> dict[str, Any]:
        """Feed one stabilized inference decision into the state machine."""
        with self._lock:
            added_word: str | None = None

            if not stable_label:
                self.no_sign_counter += 1
                self.hold_counter = max(0, self.hold_counter - 1)
                if self.hold_counter == 0:
                    self.current_candidate = None

                if self.no_sign_counter >= self.cooldown_frames:
                    # Signer returned to neutral / removed hands -> ready for next sign
                    # (including allowing intentional repeat of the same sign!)
                    self.awaiting_transition = False
                    self.last_committed_label = None
                    self.recognition_status = "idle" if not has_hands else "ready"
                elif self.awaiting_transition:
                    self.recognition_status = "cooldown"
                else:
                    self.recognition_status = "idle" if not has_hands else "ready"

                return {"added_word": None, "status": self.recognition_status}

            # Valid gesture detected
            self.no_sign_counter = 0

            # If user is still holding the exact gesture we just committed, suppress repeat
            if self.awaiting_transition and stable_label == self.last_committed_label:
                self.recognition_status = "cooldown"
                self.current_candidate = stable_label
                self.hold_counter = 0
                return {"added_word": None, "status": self.recognition_status}

            # Transitioned directly to a NEW different sign -> clear previous suppression
            if stable_label != self.last_committed_label:
                self.awaiting_transition = False

            if stable_label == self.current_candidate:
                self.hold_counter += 1
            else:
                self.current_candidate = stable_label
                self.hold_counter = 1

            self.recognition_status = "detecting"

            if self.hold_counter >= self.hold_frames:
                if self.auto_add:
                    added_word = self._commit_label_locked(stable_label)
                    self.hold_counter = 0
                    self.recognition_status = "confirmed"
                else:
                    self.pending_word = stable_label
                    self.hold_counter = self.hold_frames
                    self.recognition_status = "held"

            return {"added_word": added_word, "status": self.recognition_status}

    def _commit_label_locked(self, label: str) -> str:
        readable = format_sign_for_text(label)
        self.custom_sentence_override = None
        self.words.append(readable)
        self.raw_glosses.append(label)
        self.last_committed_label = label
        self.awaiting_transition = True
        self.pending_word = None
        self.revision += 1
        self.last_word_added_at = time.time()
        return readable

    def confirm_pending(self) -> str | None:
        with self._lock:
            if not self.pending_word:
                return None
            label = self.pending_word
            added = self._commit_label_locked(label)
            self.hold_counter = 0
            self.recognition_status = "confirmed"
            return added

    def skip_pending(self) -> None:
        with self._lock:
            if self.pending_word:
                self.last_committed_label = self.pending_word
                self.awaiting_transition = True
            self.pending_word = None
            self.hold_counter = 0
            self.current_candidate = None
            self.recognition_status = "cooldown"

    def add_custom_text(self, text: str) -> str | None:
        cleaned = " ".join(text.strip().split())
        if not cleaned:
            return None
        with self._lock:
            self.custom_sentence_override = None
            self.words.append(cleaned)
            self.raw_glosses.append(cleaned)
            self.revision += 1
            self.last_word_added_at = time.time()
            return cleaned

    def set_sentence(self, text: str) -> str:
        """Allow the user to freely edit the full sentence before speaking."""
        cleaned = " ".join(text.strip().split())
        with self._lock:
            if not cleaned:
                self.words.clear()
                self.raw_glosses.clear()
                self.custom_sentence_override = None
            else:
                self.words = cleaned.split(" ")
                self.raw_glosses = list(self.words)
                self.custom_sentence_override = cleaned
            self.revision += 1
            self.last_word_added_at = time.time()
            return cleaned

    def undo_last(self) -> str | None:
        with self._lock:
            if not self.words:
                return None
            removed = self.words.pop()
            if self.raw_glosses:
                self.raw_glosses.pop()
            self.custom_sentence_override = None
            self.revision += 1
            return removed

    def remove_at(self, index: int) -> str | None:
        with self._lock:
            if 0 <= index < len(self.words):
                removed = self.words.pop(index)
                if index < len(self.raw_glosses):
                    self.raw_glosses.pop(index)
                self.custom_sentence_override = None
                self.revision += 1
                return removed
            return None

    def clear(self) -> None:
        with self._lock:
            self.words.clear()
            self.raw_glosses.clear()
            self.custom_sentence_override = None
            self.pending_word = None
            self.current_candidate = None
            self.hold_counter = 0
            self.last_committed_label = None
            self.awaiting_transition = False
            self.no_sign_counter = 0
            self.recognition_status = "idle"
            self.revision += 1
            self.last_spoken_revision = self.revision
            self.last_word_added_at = None

    def mark_spoken(self, revision: int | None = None) -> None:
        with self._lock:
            self.last_spoken_revision = self.revision if revision is None else max(
                self.last_spoken_revision, int(revision)
            )

    def configure(
        self,
        auto_add: bool | None = None,
        hold_frames: int | None = None,
        cooldown_frames: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if auto_add is not None:
                self.auto_add = bool(auto_add)
                if self.auto_add:
                    self.pending_word = None
            if hold_frames is not None:
                self.hold_frames = max(2, min(20, int(hold_frames)))
            if cooldown_frames is not None:
                self.cooldown_frames = max(2, min(30, int(cooldown_frames)))
            return {
                "auto_add": self.auto_add,
                "hold_frames": self.hold_frames,
                "cooldown_frames": self.cooldown_frames,
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            sentence = (
                self.custom_sentence_override
                if self.custom_sentence_override is not None
                else " ".join(self.words)
            )
            if sentence:
                sentence = sentence[0].upper() + sentence[1:]
            hold_progress = min(100, round((self.hold_counter / max(1, self.hold_frames)) * 100))
            seconds_since_word = (
                round(time.time() - self.last_word_added_at, 2)
                if self.last_word_added_at is not None
                else None
            )
            return {
                "sentence_words": list(self.words),
                "raw_glosses": list(self.raw_glosses),
                "sentence": sentence,
                "pending_word": self.pending_word,
                "pending_word_display": format_sign_for_text(self.pending_word)
                if self.pending_word
                else None,
                "hold_progress": hold_progress,
                "hold_frames": self.hold_frames,
                "cooldown_frames": self.cooldown_frames,
                "auto_add": self.auto_add,
                "awaiting_transition": self.awaiting_transition,
                "recognition_status": self.recognition_status,
                "revision": self.revision,
                "last_spoken_revision": self.last_spoken_revision,
                "has_unspoken_changes": bool(sentence) and self.revision > self.last_spoken_revision,
                "seconds_since_word": seconds_since_word,
            }
