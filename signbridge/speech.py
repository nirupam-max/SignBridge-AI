"""Text-to-Speech service with in-memory gTTS audio and honest offline capability checks."""

from __future__ import annotations

import io
import logging
import platform
import subprocess
import threading
from dataclasses import dataclass
from typing import Any

from config import resolve_language

logger = logging.getLogger(__name__)


@dataclass
class SpeechAudioResult:
    audio_bytes: bytes
    mimetype: str
    language: str
    language_code: str
    provider: str
    slow: bool = False


class SpeechService:
    """Synthesizes speech for English, Telugu, Hindi, and additional gTTS languages.

    Design principles:
    - Generates MP3 bytes strictly in memory (io.BytesIO) so no temp files leak on disk.
    - Inspects real Windows SAPI installed voices to honestly report offline capability.
    - Caches a small set of recently generated audio clips for instant Repeat playback.
    - Never blocks the webcam recognition loop (invoked from HTTP routes / background calls).
    """

    def __init__(self, max_cache_items: int = 30) -> None:
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str, bool], bytes] = {}
        self._cache_order: list[tuple[str, str, bool]] = []
        self.max_cache_items = max_cache_items
        self._gtts_langs: dict[str, str] | None = None
        self._offline_voices: list[dict[str, str]] | None = None
        self.last_online_ok: bool | None = None

    def get_gtts_languages(self) -> dict[str, str]:
        if self._gtts_langs is None:
            try:
                from gtts.lang import tts_langs

                self._gtts_langs = tts_langs()
            except Exception as exc:
                logger.warning("Could not query gTTS languages: %s", exc)
                self._gtts_langs = {}
        return self._gtts_langs

    def detect_offline_system_voices(self, force_refresh: bool = False) -> list[dict[str, str]]:
        """Detect actual OS offline TTS voices (Windows SAPI). Never fabricates support."""
        if self._offline_voices is not None and not force_refresh:
            return self._offline_voices

        voices: list[dict[str, str]] = []
        if platform.system() == "Windows":
            try:
                ps_cmd = (
                    "Add-Type -AssemblyName System.Speech; "
                    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    "$s.GetInstalledVoices() | Where-Object { $_.Enabled } | "
                    "ForEach-Object { Write-Output ($_.VoiceInfo.Name + '|' + $_.VoiceInfo.Culture.Name) }; "
                    "$s.Dispose()"
                )
                proc = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", ps_cmd],
                    capture_output=True,
                    text=True,
                    timeout=6,
                    check=False,
                )
                if proc.returncode == 0:
                    for line in proc.stdout.splitlines():
                        if "|" in line:
                            name, culture = line.split("|", 1)
                            voices.append({"name": name.strip(), "culture": culture.strip()})
            except Exception as exc:
                logger.warning("Failed to inspect Windows SAPI voices: %s", exc)

        self._offline_voices = voices
        return voices

    def offline_support_summary(self) -> dict[str, Any]:
        voices = self.detect_offline_system_voices()
        cultures = {v["culture"].lower() for v in voices}
        return {
            "installed_voices": voices,
            "english_offline": any(c.startswith("en") for c in cultures),
            "telugu_offline": any(c.startswith("te") for c in cultures),
            "hindi_offline": any(c.startswith("hi") for c in cultures),
            "note": (
                "Browser Web Speech API can use installed desktop voices offline "
                "(currently only English desktop voices are installed on this machine if Telugu/Hindi show False). "
                "Telugu and Hindi speech use gTTS over the internet unless Windows language speech packs are installed."
            ),
        }

    def synthesize(
        self, text: str, language: str | None, slow: bool = False
    ) -> SpeechAudioResult:
        """Convert already-translated text into MP3 bytes via gTTS."""
        lang = resolve_language(language)
        cleaned = " ".join((text or "").strip().split())
        if not cleaned:
            raise ValueError("Cannot synthesize empty text.")

        gtts_langs = self.get_gtts_languages()
        if gtts_langs and lang.gtts_code not in gtts_langs:
            raise ValueError(f"gTTS does not support language '{lang.display_name}' ({lang.gtts_code}).")

        cache_key = (cleaned, lang.gtts_code, bool(slow))
        with self._lock:
            if cache_key in self._cache:
                return SpeechAudioResult(
                    audio_bytes=self._cache[cache_key],
                    mimetype="audio/mpeg",
                    language=lang.display_name,
                    language_code=lang.gtts_code,
                    provider="gtts-cache",
                    slow=bool(slow),
                )

        try:
            from gtts import gTTS

            buf = io.BytesIO()
            tts = gTTS(text=cleaned, lang=lang.gtts_code, slow=bool(slow))
            tts.write_to_fp(buf)
            audio_bytes = buf.getvalue()
            if not audio_bytes:
                raise RuntimeError("gTTS returned empty audio stream")

            with self._lock:
                self._cache[cache_key] = audio_bytes
                self._cache_order.append(cache_key)
                while len(self._cache_order) > self.max_cache_items:
                    old = self._cache_order.pop(0)
                    self._cache.pop(old, None)
                self.last_online_ok = True

            return SpeechAudioResult(
                audio_bytes=audio_bytes,
                mimetype="audio/mpeg",
                language=lang.display_name,
                language_code=lang.gtts_code,
                provider="gtts",
                slow=bool(slow),
            )
        except Exception as exc:
            with self._lock:
                self.last_online_ok = False
            logger.exception("gTTS synthesis failed for %s", lang.display_name)
            raise RuntimeError(
                f"Voice synthesis failed for {lang.display_name}. "
                "Check internet connection (English can fall back to browser offline voice)."
            ) from exc

    def status_dict(self) -> dict[str, Any]:
        gtts_langs = self.get_gtts_languages()
        offline = self.offline_support_summary()
        return {
            "gtts_available": bool(gtts_langs),
            "gtts_supports_english": "en" in gtts_langs,
            "gtts_supports_telugu": "te" in gtts_langs,
            "gtts_supports_hindi": "hi" in gtts_langs,
            "last_online_ok": self.last_online_ok,
            "offline": offline,
        }
