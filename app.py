"""SignBridge AI — Real-Time Indian Sign Language to Speech Translator.

Flask entry point preserving the existing GestureTalk model and routes while adding
modular services, Telugu/Hindi/English speech output, reliable sentence construction,
and an expandable ISL Dataset & Training Studio.
"""

from __future__ import annotations

import atexit
import io
import logging
import os
from logging.handlers import RotatingFileHandler
from urllib.parse import quote

# Reduce noisy TensorFlow C++ logs before importing TF
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from flask import Flask, Response, jsonify, render_template, request, send_file
from flask_cors import CORS

from config import (
    DEFAULT_CAMERA_INDEX,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_HOST,
    DEFAULT_PORT,
    LOG_DIR,
    SUPPORTED_LANGUAGES,
    resolve_language,
)
from signbridge.alphabet import AlphabetDatasetManager, AlphabetRecognizer
from signbridge.dataset_manager import DatasetManager, sanitize_label
from signbridge.pipeline import SignBridgePipeline
from signbridge.recognizer import GestureRecognizer, ModelRegistry
from signbridge.sentence_builder import SentenceBuilder
from signbridge.speech import SpeechService
from signbridge.trainer import TrainingJobManager
from signbridge.translator import TranslationService


def _configure_logging() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / "signbridge.log"
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not root.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        fh = RotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=2, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(sh)
        root.addHandler(fh)
    return logging.getLogger("signbridge.app")


logger = _configure_logging()


def create_app(load_model_on_start: bool = True) -> Flask:
    flask_app = Flask(__name__)
    CORS(flask_app)

    registry = ModelRegistry()
    recognizer = GestureRecognizer(registry=registry, confidence_threshold=DEFAULT_CONF_THRESHOLD)
    alphabet_recognizer = AlphabetRecognizer()
    alphabet_dataset = AlphabetDatasetManager()
    sentence_builder = SentenceBuilder(auto_add=True)
    dataset_manager = DatasetManager()
    trainer = TrainingJobManager(dataset_manager=dataset_manager, registry=registry)
    translator = TranslationService()
    speech = SpeechService()
    pipeline = SignBridgePipeline(
        recognizer=recognizer,
        sentence_builder=sentence_builder,
        dataset_manager=dataset_manager,
        alphabet_recognizer=alphabet_recognizer,
        alphabet_dataset=alphabet_dataset,
        camera_index=DEFAULT_CAMERA_INDEX,
    )

    if load_model_on_start:
        recognizer.load_active_model()
        alphabet_recognizer.load()

    atexit.register(pipeline.stop)

    # Expose services on app for testing / inspection
    flask_app.config["SIGNBRIDGE"] = {
        "registry": registry,
        "recognizer": recognizer,
        "alphabet_recognizer": alphabet_recognizer,
        "alphabet_dataset": alphabet_dataset,
        "sentence_builder": sentence_builder,
        "dataset_manager": dataset_manager,
        "trainer": trainer,
        "translator": translator,
        "speech": speech,
        "pipeline": pipeline,
    }

    # =========================
    # PAGE ROUTES
    # =========================

    @flask_app.route("/")
    def landing():
        return render_template("landing.html", model=recognizer.status_dict())

    @flask_app.route("/app")
    def index():
        return render_template(
            "index.html",
            languages=SUPPORTED_LANGUAGES,
            model=recognizer.status_dict(),
        )

    @flask_app.route("/studio")
    def studio():
        return render_template(
            "studio.html",
            model=recognizer.status_dict(),
        )

    # =========================
    # VIDEO & CAMERA ROUTES
    # =========================

    @flask_app.route("/video_feed")
    def video_feed():
        if not pipeline.camera.is_running:
            ok, err = pipeline.start()
            if not ok:
                return jsonify({"error": err or "Could not open webcam."}), 503
        return Response(
            pipeline.mjpeg_generator(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )

    @flask_app.route("/api/start_camera", methods=["POST"])
    def start_camera():
        ok, err = pipeline.start()
        if not ok:
            return jsonify({"status": "error", "error": err}), 503
        return jsonify({"status": "running"})

    @flask_app.route("/api/stop_camera", methods=["POST"])
    def stop_camera():
        pipeline.stop()
        return jsonify({"status": "stopped"})

    @flask_app.route("/api/camera_options", methods=["POST"])
    def camera_options():
        data = request.get_json(silent=True) or {}
        if "show_landmarks" in data:
            pipeline.show_landmarks = bool(data["show_landmarks"])
        if "mirror" in data:
            pipeline.mirror = bool(data["mirror"])
        return jsonify(
            {
                "status": "ok",
                "show_landmarks": pipeline.show_landmarks,
                "mirror": pipeline.mirror,
            }
        )

    # =========================
    # LIVE STATE & SETTINGS
    # =========================

    @flask_app.route("/api/state")
    def get_state():
        return jsonify(pipeline.get_state())

    @flask_app.route("/api/status")
    def get_system_status():
        model_status = recognizer.status_dict()
        speech_status = speech.status_dict()
        return jsonify(
            {
                "camera": {
                    "status": pipeline.camera.status,
                    "running": pipeline.camera.is_running,
                    "fps": pipeline.camera.fps,
                    "error": pipeline.camera.error,
                },
                "model": model_status,
                "alphabet": alphabet_recognizer.status_dict(),
                "speech": speech_status,
                "translation": {
                    "last_online_ok": translator.last_online_ok,
                    "providers": ["mymemory", "google", "offline-glossary (27 signs)"],
                },
                "languages": [
                    {
                        "name": lang.display_name,
                        "code": lang.gtts_code,
                        "native": lang.native_name,
                        "primary": lang.primary,
                    }
                    for lang in SUPPORTED_LANGUAGES
                ],
                "privacy": {
                    "webcam_local_only": True,
                    "text_sent_online_for_translation_and_gtts": True,
                },
            }
        )

    @flask_app.route("/api/mode", methods=["POST"])
    def set_recognition_mode():
        data = request.get_json(silent=True) or {}
        mode = pipeline.set_mode(str(data.get("mode", "words")))
        return jsonify(
            {
                "status": "ok",
                "mode": mode,
                "alphabet": alphabet_recognizer.status_dict(),
            }
        )

    @flask_app.route("/api/letter_action", methods=["POST"])
    def letter_action():
        data = request.get_json(silent=True) or {}
        action = str(data.get("action", "")).strip().lower()
        res = pipeline.letter_action(action)
        return jsonify({"status": "ok", **res, **sentence_builder.snapshot()})

    @flask_app.route("/api/alphabet/status", methods=["GET"])
    def alphabet_status():
        return jsonify(
            {
                "model": alphabet_recognizer.status_dict(),
                "counts": alphabet_dataset.counts(),
            }
        )

    @flask_app.route("/api/alphabet/capture", methods=["POST"])
    def alphabet_capture():
        data = request.get_json(silent=True) or {}
        label = str(data.get("label", ""))
        count = int(data.get("count", 30))
        ok, msg = pipeline.start_alphabet_capture(label, count=count)
        if not ok:
            return jsonify({"error": msg}), 400
        return jsonify({"status": "started", "message": msg})

    @flask_app.route("/api/alphabet/train", methods=["POST"])
    def alphabet_train():
        data = request.get_json(silent=True) or {}
        epochs = int(data.get("epochs", 35))
        try:
            metrics = alphabet_dataset.train(epochs=epochs)
            alphabet_recognizer.load()
            return jsonify({"status": "ok", "metrics": metrics})
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @flask_app.route("/api/alphabet/import_csv", methods=["POST"])
    def alphabet_import_csv():
        if "file" not in request.files:
            return jsonify({"error": "No CSV file uploaded."}), 400
        f = request.files["file"]
        if not f.filename or not f.filename.lower().endswith(".csv"):
            return jsonify({"error": "Please upload a .csv file (label + 42 normalized x,y columns)."}), 400
        dest = alphabet_dataset.csv_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        f.save(str(dest))
        return jsonify({"status": "ok", "counts": alphabet_dataset.counts()})

    @flask_app.route("/api/settings", methods=["POST"])
    def update_settings():
        data = request.get_json(silent=True) or {}
        out: dict = {}
        if "confidence_threshold" in data:
            out["confidence_threshold"] = recognizer.set_confidence_threshold(
                float(data["confidence_threshold"])
            )
        sb_updates = sentence_builder.configure(
            auto_add=data.get("auto_add"),
            hold_frames=data.get("hold_frames"),
            cooldown_frames=data.get("cooldown_frames"),
        )
        out.update(sb_updates)
        return jsonify({"status": "ok", **out})

    # =========================
    # SENTENCE BUILDER ROUTES
    # =========================

    @flask_app.route("/api/confirm_word", methods=["POST"])
    def confirm_word():
        added = sentence_builder.confirm_pending()
        return jsonify({"status": "ok", "added": added, **sentence_builder.snapshot()})

    @flask_app.route("/api/skip_word", methods=["POST"])
    def skip_word():
        sentence_builder.skip_pending()
        return jsonify({"status": "skipped", **sentence_builder.snapshot()})

    @flask_app.route("/api/add_custom_text", methods=["POST"])
    def add_custom_text():
        data = request.get_json(silent=True) or {}
        added = sentence_builder.add_custom_text(str(data.get("text", "")))
        if not added:
            return jsonify({"error": "Please enter a non-empty word or phrase."}), 400
        return jsonify({"status": "ok", "added": added, **sentence_builder.snapshot()})

    @flask_app.route("/api/edit_sentence", methods=["POST"])
    def edit_sentence():
        data = request.get_json(silent=True) or {}
        updated = sentence_builder.set_sentence(str(data.get("sentence", "")))
        return jsonify({"status": "ok", "sentence": updated, **sentence_builder.snapshot()})

    @flask_app.route("/api/remove_last_word", methods=["POST"])
    def remove_last_word():
        removed = sentence_builder.undo_last()
        return jsonify({"status": "removed", "removed": removed, **sentence_builder.snapshot()})

    @flask_app.route("/api/remove_word_at", methods=["POST"])
    def remove_word_at():
        data = request.get_json(silent=True) or {}
        try:
            idx = int(data.get("index", -1))
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid word index."}), 400
        removed = sentence_builder.remove_at(idx)
        return jsonify({"status": "ok", "removed": removed, **sentence_builder.snapshot()})

    @flask_app.route("/api/clear_sentence", methods=["POST"])
    def clear_sentence():
        sentence_builder.clear()
        return jsonify({"status": "cleared", **sentence_builder.snapshot()})

    @flask_app.route("/api/mark_spoken", methods=["POST"])
    def mark_spoken():
        data = request.get_json(silent=True) or {}
        rev = data.get("revision")
        sentence_builder.mark_spoken(int(rev) if rev is not None else None)
        return jsonify({"status": "ok"})

    # =========================
    # TRANSLATE & SPEAK ROUTES
    # =========================

    @flask_app.route("/api/translate", methods=["POST"])
    def translate():
        data = request.get_json(silent=True) or {}
        sentence = str(data.get("sentence", "")).strip()
        language = data.get("language", "English")
        if not sentence:
            return jsonify({"error": "Sentence is empty."}), 400

        result = translator.translate(sentence, language)
        status_code = 200 if result.translated_text else 503
        return jsonify(result.to_dict()), status_code

    @flask_app.route("/api/speak", methods=["POST"])
    def speak():
        data = request.get_json(silent=True) or {}
        raw_sentence = str(data.get("sentence", "")).strip()
        pretranslated = str(data.get("translated_text", "")).strip()
        language_input = data.get("language", "English")
        slow = bool(data.get("slow", False))
        lang = resolve_language(language_input)

        if not raw_sentence and not pretranslated:
            return jsonify({"error": "There is no text to speak."}), 400

        # Step 1: Translate if caller didn't supply already-translated text
        if pretranslated:
            text_to_speak = pretranslated
            translation_provider = "provided"
            offline_fallback = False
        else:
            tr = translator.translate(raw_sentence, lang.display_name)
            if not tr.translated_text:
                return (
                    jsonify(
                        {
                            "error": tr.error or f"Translation failed for {lang.display_name}.",
                            "language": lang.display_name,
                            "language_code": lang.gtts_code,
                            "offline_english_available": lang.gtts_code == "en",
                        }
                    ),
                    503,
                )
            text_to_speak = tr.translated_text
            translation_provider = tr.provider
            offline_fallback = tr.offline_fallback

        # Step 2: Synthesize speech with gTTS in memory (no leaked temp files)
        try:
            audio = speech.synthesize(text_to_speak, lang.display_name, slow=slow)
        except Exception as exc:
            return (
                jsonify(
                    {
                        "error": str(exc),
                        "translated": text_to_speak,
                        "language": lang.display_name,
                        "language_code": lang.gtts_code,
                        "translation_provider": translation_provider,
                        "offline_fallback_recommended": lang.gtts_code == "en",
                    }
                ),
                503,
            )

        rev = data.get("revision")
        if rev is not None:
            try:
                sentence_builder.mark_spoken(int(rev))
            except (TypeError, ValueError):
                pass

        resp = send_file(io.BytesIO(audio.audio_bytes), mimetype=audio.mimetype)
        resp.headers["X-Translated-Text"] = quote(text_to_speak)
        resp.headers["X-Translation-Provider"] = translation_provider
        resp.headers["X-Translation-Offline"] = "1" if offline_fallback else "0"
        resp.headers["X-TTS-Provider"] = audio.provider
        resp.headers["X-Language-Code"] = audio.language_code
        resp.headers["Access-Control-Expose-Headers"] = (
            "X-Translated-Text, X-Translation-Provider, X-Translation-Offline, "
            "X-TTS-Provider, X-Language-Code"
        )
        return resp

    # =========================
    # STUDIO: DATASET & MODELS
    # =========================

    @flask_app.route("/api/studio/labels", methods=["GET"])
    def studio_list_labels():
        return jsonify(
            {
                "labels": dataset_manager.list_labels(),
                "active_model_vocab": recognizer.get_vocabulary(),
            }
        )

    @flask_app.route("/api/studio/labels", methods=["POST"])
    def studio_create_label():
        data = request.get_json(silent=True) or {}
        try:
            created = dataset_manager.create_label(str(data.get("label", "")))
            return jsonify({"status": "ok", **created})
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @flask_app.route("/api/studio/labels/<label_name>", methods=["DELETE"])
    def studio_delete_label(label_name: str):
        try:
            deleted = dataset_manager.delete_label(label_name)
            if not deleted:
                return jsonify({"error": f"Label '{label_name}' not found."}), 404
            return jsonify({"status": "deleted", "label": sanitize_label(label_name)})
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @flask_app.route("/api/studio/record", methods=["POST"])
    def studio_start_record():
        data = request.get_json(silent=True) or {}
        try:
            label = sanitize_label(str(data.get("label", "")))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        countdown = float(data.get("countdown_seconds", 2.0))
        extractor_mode = str(data.get("extractor_mode", "per_hand_v2"))
        if extractor_mode not in ("per_hand_v2", "legacy_v1"):
            extractor_mode = "per_hand_v2"
        ok, msg = pipeline.start_recording(label, countdown_seconds=countdown, extractor_mode=extractor_mode)
        if not ok:
            return jsonify({"error": msg}), 503
        return jsonify({"status": "started", "label": label, "extractor_mode": extractor_mode})

    @flask_app.route("/api/studio/record/cancel", methods=["POST"])
    def studio_cancel_record():
        pipeline.cancel_recording()
        return jsonify({"status": "cancelled"})

    @flask_app.route("/api/studio/validate", methods=["GET"])
    def studio_validate():
        return jsonify(dataset_manager.validate())

    @flask_app.route("/api/studio/train", methods=["POST"])
    def studio_train():
        data = request.get_json(silent=True) or {}
        name = str(data.get("model_name", "SignBridge Custom LSTM")).strip() or "SignBridge Custom LSTM"
        epochs = int(data.get("epochs", 40))
        batch_size = int(data.get("batch_size", 16))
        extractor_mode = str(data.get("extractor_mode", "per_hand_v2"))
        ok, msg = trainer.start_training(
            model_name=name, epochs=epochs, batch_size=batch_size, extractor_mode=extractor_mode
        )
        if not ok:
            return jsonify({"error": msg}), 400
        return jsonify({"status": "started", "message": msg})

    @flask_app.route("/api/studio/train/status", methods=["GET"])
    def studio_train_status():
        return jsonify(trainer.get_status())

    @flask_app.route("/api/models", methods=["GET"])
    def list_models():
        data = registry.load()
        return jsonify(
            {
                "active_model_id": data.get("active_model_id"),
                "models": data.get("models", []),
                "loaded_status": recognizer.status_dict(),
            }
        )

    @flask_app.route("/api/models/activate", methods=["POST"])
    def activate_model():
        data = request.get_json(silent=True) or {}
        model_id = str(data.get("model_id", "")).strip()
        try:
            entry = registry.set_active(model_id)
        except KeyError as exc:
            return jsonify({"error": str(exc)}), 404
        ok, err = recognizer.load_model_entry(entry)
        if not ok:
            return jsonify({"error": err}), 500
        return jsonify({"status": "ok", "active_model": recognizer.status_dict()})

    return flask_app


# Only load the model automatically when run directly or imported by a WSGI server
app = create_app(load_model_on_start=os.environ.get("SIGNBRIDGE_SKIP_MODEL_LOAD") != "1")


if __name__ == "__main__":
    logger.info("Starting SignBridge AI on http://%s:%s", DEFAULT_HOST, DEFAULT_PORT)
    # use_reloader=False prevents Flask from opening the webcam/loading TensorFlow twice
    app.run(host=DEFAULT_HOST, port=DEFAULT_PORT, debug=False, threaded=True, use_reloader=False)
