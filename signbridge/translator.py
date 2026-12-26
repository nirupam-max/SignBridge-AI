"""Multi-provider text translator with caching and offline ISL glossary fallback."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any

from config import OFFLINE_GLOSSARY, resolve_language

logger = logging.getLogger(__name__)


@dataclass
class TranslationResult:
    source_text: str
    translated_text: str
    language: str
    language_code: str
    provider: str  # identity | cache | mymemory | google | offline-glossary | unavailable
    offline_fallback: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_text": self.source_text,
            "translated": self.translated_text,
            "language": self.language,
            "language_code": self.language_code,
            "provider": self.provider,
            "offline_fallback": self.offline_fallback,
            "error": self.error,
        }


def normalize_sentence_for_translation(text: str) -> str:
    """Clean underscores and extra whitespace from sign gloss sentences."""
    if not text:
        return ""
    cleaned = " ".join(text.replace("_", " ").strip().split())
    return cleaned


class TranslationService:
    """Translates English ISL sentences into English, Telugu, Hindi, and other languages.

    Uses NO paid API keys:
    1. Passthrough for English (offline, instant, zero network traffic).
    2. In-memory cache for repeated phrases.
    3. deep_translator.MyMemoryTranslator (primary online provider — avoids Google scraping 429s).
    4. deep_translator.GoogleTranslator (backup online provider).
    5. Built-in 27-sign offline glossary fallback for Telugu/Hindi when offline.
    """

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str], TranslationResult] = {}
        self._lock = threading.Lock()
        self.last_online_ok: bool | None = None

    def translate(self, text: str, language: str | None) -> TranslationResult:
        lang = resolve_language(language)
        cleaned = normalize_sentence_for_translation(text)

        if not cleaned:
            return TranslationResult(
                source_text="",
                translated_text="",
                language=lang.display_name,
                language_code=lang.gtts_code,
                provider="identity",
            )

        # English sign text doesn't need online translation
        if lang.gtts_code == "en":
            formatted = cleaned[0].upper() + cleaned[1:]
            return TranslationResult(
                source_text=cleaned,
                translated_text=formatted,
                language=lang.display_name,
                language_code=lang.gtts_code,
                provider="identity",
            )

        cache_key = (cleaned.lower(), lang.gtts_code)
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return TranslationResult(
                    source_text=cleaned,
                    translated_text=cached.translated_text,
                    language=lang.display_name,
                    language_code=lang.gtts_code,
                    provider=f"cache ({cached.provider})",
                    offline_fallback=cached.offline_fallback,
                )

        errors: list[str] = []

        # Provider 1: MyMemoryTranslator (no API key, reliable for en -> te/hi)
        try:
            from deep_translator import MyMemoryTranslator

            translated = MyMemoryTranslator(
                source="en-GB", target=lang.mymemory_code
            ).translate(cleaned)
            if translated and translated.strip():
                result = TranslationResult(
                    source_text=cleaned,
                    translated_text=translated.strip(),
                    language=lang.display_name,
                    language_code=lang.gtts_code,
                    provider="mymemory",
                )
                with self._lock:
                    self._cache[cache_key] = result
                    self.last_online_ok = True
                return result
        except Exception as exc:
            errors.append(f"MyMemory: {exc}")
            logger.warning("MyMemory translation failed for %s: %s", lang.display_name, exc)

        # Provider 2: GoogleTranslator fallback
        try:
            from deep_translator import GoogleTranslator

            translated = GoogleTranslator(source="en", target=lang.google_code).translate(cleaned)
            if translated and translated.strip():
                result = TranslationResult(
                    source_text=cleaned,
                    translated_text=translated.strip(),
                    language=lang.display_name,
                    language_code=lang.gtts_code,
                    provider="google",
                )
                with self._lock:
                    self._cache[cache_key] = result
                    self.last_online_ok = True
                return result
        except Exception as exc:
            errors.append(f"Google: {exc}")
            logger.warning("Google translation failed for %s: %s", lang.display_name, exc)

        with self._lock:
            self.last_online_ok = False

        # Provider 3: Offline glossary fallback (explicitly labeled) for supported 27 signs
        glossary = OFFLINE_GLOSSARY.get(lang.gtts_code)
        if glossary:
            offline_text = self._translate_with_glossary(cleaned, glossary)
            if offline_text:
                return TranslationResult(
                    source_text=cleaned,
                    translated_text=offline_text,
                    language=lang.display_name,
                    language_code=lang.gtts_code,
                    provider="offline-glossary",
                    offline_fallback=True,
                    error="Online translation unavailable; used built-in word glossary.",
                )

        return TranslationResult(
            source_text=cleaned,
            translated_text="",
            language=lang.display_name,
            language_code=lang.gtts_code,
            provider="unavailable",
            error=f"Translation failed for {lang.display_name}. Check internet connection. ({'; '.join(errors)})",
        )

    def _translate_with_glossary(self, cleaned: str, glossary: dict[str, str]) -> str | None:
        # Match multi-word glosses longest-first
        norm_map = {k.replace("_", " ").lower(): v for k, v in glossary.items()}
        # Handle "don't" mapping to "DONT"
        if "dont" in norm_map:
            norm_map["don't"] = norm_map["dont"]

        keys = sorted(norm_map.keys(), key=len, reverse=True)
        remaining = cleaned.lower()
        out_tokens: list[str] = []
        matched_any = False

        while remaining.strip():
            remaining = remaining.lstrip(" ,.!?;:")
            if not remaining:
                break
            matched = False
            for k in keys:
                if remaining == k or remaining.startswith(k + " "):
                    out_tokens.append(norm_map[k])
                    remaining = remaining[len(k):]
                    matched = True
                    matched_any = True
                    break
            if not matched:
                parts = remaining.split(" ", 1)
                out_tokens.append(parts[0])
                remaining = parts[1] if len(parts) > 1 else ""

        return " ".join(out_tokens) if matched_any else None
