"""Central configuration for SignBridge AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
LEGACY_MODEL_PATH = BASE_DIR / "isl_lstm_model.keras"
LEGACY_LABELS_NPY_PATH = BASE_DIR / "labels.npy"
LEGACY_LABELS_CSV_PATH = BASE_DIR / "labels.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_REGISTRY_PATH = MODELS_DIR / "registry.json"
DATASET_DIR = BASE_DIR / "dataset"
LOG_DIR = BASE_DIR / "logs"

# Sequence & feature constants matching the existing trained model
SEQUENCE_LENGTH = 20
FEATURE_DIM = 126  # 2 hands * 21 landmarks * (x, y, z)
NO_SIGN_LABEL = "NO_SIGN"


@dataclass(frozen=True)
class LanguageConfig:
    display_name: str
    gtts_code: str
    mymemory_code: str
    google_code: str
    native_name: str
    primary: bool = False


# Primary languages requested first, followed by additional supported languages.
SUPPORTED_LANGUAGES: tuple[LanguageConfig, ...] = (
    LanguageConfig("English", "en", "en-GB", "en", "English", primary=True),
    LanguageConfig("Telugu", "te", "te-IN", "te", "తెలుగు", primary=True),
    LanguageConfig("Hindi", "hi", "hi-IN", "hi", "हिन्दी", primary=True),
    LanguageConfig("Tamil", "ta", "ta-IN", "ta", "தமிழ்"),
    LanguageConfig("Kannada", "kn", "kn-IN", "kn", "ಕನ್ನಡ"),
    LanguageConfig("Malayalam", "ml", "ml-IN", "ml", "മലയാളം"),
    LanguageConfig("Marathi", "mr", "mr-IN", "mr", "मराठी"),
    LanguageConfig("Bengali", "bn", "bn-IN", "bn", "বাংলা"),
    LanguageConfig("Gujarati", "gu", "gu-IN", "gu", "ગુજરાતી"),
    LanguageConfig("Punjabi", "pa", "pa-IN", "pa", "ਪੰਜਾਬੀ"),
    LanguageConfig("Urdu", "ur", "ur-PK", "ur", "اردو"),
    LanguageConfig("Nepali", "ne", "ne-NP", "ne", "नेपाली"),
    LanguageConfig("Spanish", "es", "es-ES", "es", "Español"),
    LanguageConfig("French", "fr", "fr-FR", "fr", "Français"),
    LanguageConfig("German", "de", "de-DE", "de", "Deutsch"),
    LanguageConfig("Arabic", "ar", "ar-SA", "ar", "العربية"),
    LanguageConfig("Portuguese", "pt", "pt-BR", "pt", "Português"),
    LanguageConfig("Russian", "ru", "ru-RU", "ru", "Русский"),
    LanguageConfig("Japanese", "ja", "ja-JP", "ja", "日本語"),
    LanguageConfig("Korean", "ko", "ko-KR", "ko", "한국어"),
    LanguageConfig("Chinese", "zh-CN", "zh-CN", "zh-CN", "中文"),
)

LANGUAGE_BY_NAME: dict[str, LanguageConfig] = {
    lang.display_name: lang for lang in SUPPORTED_LANGUAGES
}
LANGUAGE_BY_CODE: dict[str, LanguageConfig] = {
    lang.gtts_code.lower(): lang for lang in SUPPORTED_LANGUAGES
}


def resolve_language(name_or_code: str | None) -> LanguageConfig:
    """Resolve a language display name or code safely, defaulting to English."""
    if not name_or_code:
        return LANGUAGE_BY_NAME["English"]
    key = name_or_code.strip()
    if key in LANGUAGE_BY_NAME:
        return LANGUAGE_BY_NAME[key]
    lowered = key.lower()
    for name, cfg in LANGUAGE_BY_NAME.items():
        if name.lower() == lowered:
            return cfg
    if lowered in LANGUAGE_BY_CODE:
        return LANGUAGE_BY_CODE[lowered]
    return LANGUAGE_BY_NAME["English"]


# Default recognition & sentence builder parameters
DEFAULT_CONF_THRESHOLD = float(os.environ.get("SIGNBRIDGE_CONF_THRESHOLD", "0.55"))
DEFAULT_HOLD_FRAMES = int(os.environ.get("SIGNBRIDGE_HOLD_FRAMES", "5"))
DEFAULT_COOLDOWN_FRAMES = int(os.environ.get("SIGNBRIDGE_COOLDOWN_FRAMES", "6"))
DEFAULT_INFERENCE_STRIDE = int(os.environ.get("SIGNBRIDGE_INFERENCE_STRIDE", "2"))
DEFAULT_CAMERA_INDEX = int(os.environ.get("SIGNBRIDGE_CAMERA_INDEX", "0"))
DEFAULT_HOST = os.environ.get("SIGNBRIDGE_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("SIGNBRIDGE_PORT", "5000"))

# Built-in offline glossary ONLY for the 27 signs supported by the legacy model.
# Used strictly as a labeled last-resort offline fallback when internet translation fails.
OFFLINE_GLOSSARY: dict[str, dict[str, str]] = {
    "te": {
        "BATHROOM": "బాత్రూమ్",
        "DONT": "వద్దు",
        "FOOD": "ఆహారం",
        "HELLO": "నమస్కారం",
        "HELP": "సహాయం",
        "I": "నేను",
        "INDIAN": "భారతీయ",
        "I_LOVE_YOU": "నేను నిన్ను ప్రేమిస్తున్నాను",
        "MY": "నా",
        "NAME_IS": "పేరు",
        "NICE": "బాగుంది",
        "NO": "కాదు",
        "OKAY": "సరే",
        "PLEASE": "దయచేసి",
        "SORRY": "క్షమించండి",
        "THANK_YOU": "ధన్యవాదాలు",
        "THIS_PLACE": "ఈ స్థలం",
        "TIME": "సమయం",
        "TO_MEET": "కలవడం",
        "UNDERSTAND": "అర్థమైంది",
        "WANT": "కావాలి",
        "WATER": "నీళ్ళు",
        "WELCOME": "స్వాగతం",
        "WHAT": "ఏమిటి",
        "WHERE": "ఎక్కడ",
        "YES": "అవును",
        "YOU": "మీరు",
    },
    "hi": {
        "BATHROOM": "बाथरूम",
        "DONT": "नहीं",
        "FOOD": "खाना",
        "HELLO": "नमस्ते",
        "HELP": "मदद",
        "I": "मैं",
        "INDIAN": "भारतीय",
        "I_LOVE_YOU": "मैं तुमसे प्यार करता हूँ",
        "MY": "मेरा",
        "NAME_IS": "नाम है",
        "NICE": "अच्छा",
        "NO": "नहीं",
        "OKAY": "ठीक है",
        "PLEASE": "कृपया",
        "SORRY": "माफ़ कीजिए",
        "THANK_YOU": "धन्यवाद",
        "THIS_PLACE": "यह जगह",
        "TIME": "समय",
        "TO_MEET": "मिलना",
        "UNDERSTAND": "समझ",
        "WANT": "चाहिए",
        "WATER": "पानी",
        "WELCOME": "स्वागत है",
        "WHAT": "क्या",
        "WHERE": "कहाँ",
        "YES": "हाँ",
        "YOU": "आप",
    },
}

# Human-friendly display formatter for sign glosses
SIGN_DISPLAY_OVERRIDES: dict[str, str] = {
    "DONT": "don't",
    "I": "I",
    "INDIAN": "Indian",
    "I_LOVE_YOU": "I love you",
    "NAME_IS": "name is",
    "THANK_YOU": "thank you",
    "THIS_PLACE": "this place",
    "TO_MEET": "to meet",
}


def format_sign_for_text(label: str) -> str:
    """Convert an uppercase ISL gloss label like THANK_YOU into readable text."""
    clean = label.strip()
    if clean in SIGN_DISPLAY_OVERRIDES:
        return SIGN_DISPLAY_OVERRIDES[clean]
    return clean.replace("_", " ").lower()
