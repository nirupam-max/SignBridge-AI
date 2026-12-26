"""Automated unit & integration tests for SignBridge AI (no webcam required)."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["SIGNBRIDGE_SKIP_MODEL_LOAD"] = "1"

from config import FEATURE_DIM, LEGACY_LABELS_NPY_PATH, LEGACY_MODEL_PATH, SEQUENCE_LENGTH, resolve_language
from signbridge.dataset_manager import DatasetManager, sanitize_label
from signbridge.landmarks import extract_landmarks_legacy_v1, extract_landmarks_per_hand_v2
from signbridge.recognizer import GestureRecognizer, ModelRegistry
from signbridge.sentence_builder import SentenceBuilder
from signbridge.speech import SpeechService
from signbridge.trainer import compute_metrics, stratified_split
from signbridge.translator import TranslationService


def _fake_hand_results(left: bool = True, right: bool = False):
    landmarks_list = []
    handedness_list = []

    def make_hand(offset_x: float, scale: float):
        lms = [
            SimpleNamespace(x=offset_x + i * 0.01 * scale, y=0.2 + (i % 5) * 0.02 * scale, z=0.0)
            for i in range(21)
        ]
        return SimpleNamespace(landmark=lms)

    if left:
        landmarks_list.append(make_hand(0.2, 1.0))
        handedness_list.append(SimpleNamespace(classification=[SimpleNamespace(label="Left")]))
    if right:
        landmarks_list.append(make_hand(0.6, 1.5))
        handedness_list.append(SimpleNamespace(classification=[SimpleNamespace(label="Right")]))

    return SimpleNamespace(multi_hand_landmarks=landmarks_list, multi_handedness=handedness_list)


class TestConfigAndLanguages(unittest.TestCase):
    def test_primary_languages_resolve(self):
        self.assertEqual(resolve_language("English").gtts_code, "en")
        self.assertEqual(resolve_language("Telugu").gtts_code, "te")
        self.assertEqual(resolve_language("te").display_name, "Telugu")
        self.assertEqual(resolve_language("Hindi").gtts_code, "hi")
        self.assertEqual(resolve_language("hindi").mymemory_code, "hi-IN")


class TestLandmarks(unittest.TestCase):
    def test_legacy_extractor_shape_and_zeros(self):
        empty = SimpleNamespace(multi_hand_landmarks=None, multi_handedness=None)
        feat, l, r, labels = extract_landmarks_legacy_v1(empty)
        self.assertEqual(feat.shape, (FEATURE_DIM,))
        self.assertFalse(l)
        self.assertFalse(r)
        self.assertEqual(labels, [])
        self.assertTrue(np.allclose(feat, 0.0))

    def test_per_hand_v2_normalizes_right_hand_independently(self):
        res = _fake_hand_results(left=False, right=True)
        feat, l, r, labels = extract_landmarks_per_hand_v2(res)
        self.assertEqual(feat.shape, (FEATURE_DIM,))
        self.assertFalse(l)
        self.assertTrue(r)
        self.assertEqual(labels, ["Right"])
        # Left half is zero; right wrist is centered at (0, 0, 0)
        self.assertTrue(np.allclose(feat[:63], 0.0))
        self.assertTrue(np.allclose(feat[63:66], 0.0))


class TestSentenceBuilder(unittest.TestCase):
    def test_auto_add_hold_and_duplicate_suppression(self):
        sb = SentenceBuilder(hold_frames=3, cooldown_frames=2, auto_add=True)
        self.assertIsNone(sb.update("HELLO", True)["added_word"])
        self.assertIsNone(sb.update("HELLO", True)["added_word"])
        # 3rd tick commits HELLO
        res = sb.update("HELLO", True)
        self.assertEqual(res["added_word"], "hello")
        # Holding HELLO further MUST NOT repeat it
        for _ in range(5):
            self.assertIsNone(sb.update("HELLO", True)["added_word"])
        self.assertEqual(sb.snapshot()["sentence_words"], ["hello"])

        # Returning to NO_SIGN for cooldown ticks unlocks intentional repeat
        sb.update(None, False)
        sb.update(None, False)
        sb.update("HELLO", True)
        sb.update("HELLO", True)
        res2 = sb.update("HELLO", True)
        self.assertEqual(res2["added_word"], "hello")
        self.assertEqual(len(sb.snapshot()["sentence_words"]), 2)

    def test_manual_confirm_skip_edit_undo_clear(self):
        sb = SentenceBuilder(hold_frames=2, cooldown_frames=2, auto_add=False)
        sb.update("THANK_YOU", True)
        sb.update("THANK_YOU", True)
        self.assertEqual(sb.snapshot()["pending_word"], "THANK_YOU")
        self.assertEqual(sb.confirm_pending(), "thank you")
        self.assertEqual(sb.snapshot()["sentence"], "Thank you")

        sb.add_custom_text("Raju")
        self.assertEqual(sb.snapshot()["sentence"], "Thank you Raju")
        sb.undo_last()
        self.assertEqual(sb.snapshot()["sentence"], "Thank you")
        sb.set_sentence("Please help me")
        self.assertEqual(sb.snapshot()["sentence"], "Please help me")
        sb.clear()
        self.assertEqual(sb.snapshot()["sentence"], "")

    def test_transition_to_different_sign_immediately(self):
        sb = SentenceBuilder(hold_frames=2, cooldown_frames=5, auto_add=True)
        sb.update("PLEASE", True)
        sb.update("PLEASE", True)
        sb.update("HELP", True)
        sb.update("HELP", True)
        self.assertEqual(sb.snapshot()["sentence_words"], ["please", "help"])


class TestTranslator(unittest.TestCase):
    def test_english_passthrough_is_offline(self):
        tr = TranslationService()
        res = tr.translate("THANK_YOU HELP", "English")
        self.assertEqual(res.translated_text, "THANK YOU HELP")
        self.assertEqual(res.provider, "identity")

    def test_offline_glossary_fallback_for_telugu_and_hindi(self):
        tr = TranslationService()
        with patch("deep_translator.MyMemoryTranslator", side_effect=RuntimeError("offline")), patch(
            "deep_translator.GoogleTranslator", side_effect=RuntimeError("offline")
        ):
            te = tr.translate("HELLO HELP", "Telugu")
            hi = tr.translate("HELLO WATER", "Hindi")
            self.assertTrue(te.offline_fallback)
            self.assertEqual(te.provider, "offline-glossary")
            self.assertIn("నమస్కారం", te.translated_text)
            self.assertTrue(hi.offline_fallback)
            self.assertIn("नमस्ते", hi.translated_text)


class TestDatasetAndTrainerHelpers(unittest.TestCase):
    def test_sanitize_label(self):
        self.assertEqual(sanitize_label("good morning!"), "GOOD_MORNING")
        with self.assertRaises(ValueError):
            sanitize_label("!")

    def test_save_and_validate_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            dm = DatasetManager(Path(tmp))
            dummy_seq = [np.ones(FEATURE_DIM, dtype=np.float32) * 0.2 for _ in range(SEQUENCE_LENGTH)]
            for _ in range(3):
                dm.save_sequence("HELLO", dummy_seq)
                dm.save_sequence("THANKS", dummy_seq)
            report = dm.validate()
            self.assertTrue(report["ready_to_train"])
            self.assertEqual(report["total_classes"], 2)
            self.assertEqual(report["total_valid_sequences"], 6)

            X, y, labels = dm.load_arrays()
            self.assertEqual(X.shape, (6, SEQUENCE_LENGTH, FEATURE_DIM))
            self.assertEqual(labels, ["HELLO", "THANKS"])
            X_tr, X_te, y_tr, y_te = stratified_split(X, y, test_ratio=0.33)
            self.assertEqual(len(X_tr) + len(X_te), 6)
            metrics = compute_metrics(y_te, y_te, labels)
            self.assertEqual(metrics["accuracy"], 100.0)


class TestRealModelAndFlaskAPI(unittest.TestCase):
    def test_legacy_model_loads_with_labels_npy(self):
        if not LEGACY_MODEL_PATH.exists() or not LEGACY_LABELS_NPY_PATH.exists():
            self.skipTest("Legacy model files not present")
        with tempfile.TemporaryDirectory() as tmp:
            reg = ModelRegistry(Path(tmp) / "registry.json")
            rec = GestureRecognizer(registry=reg)
            ok, err = rec.load_active_model()
            self.assertTrue(ok, msg=err)
            status = rec.status_dict()
            self.assertEqual(status["num_classes"], 28)
            self.assertEqual(status["vocabulary_count"], 27)
            self.assertEqual(status["sequence_length"], 20)
            self.assertEqual(status["feature_dim"], 126)
            # Verify prediction runs with correct shape
            out = rec.predict_sequence(np.zeros((20, 126), dtype=np.float32))
            self.assertIn(out["label"], rec.labels)

    def test_flask_routes_and_sentence_flow(self):
        import app as sb_app_mod

        flask_app = sb_app_mod.create_app(load_model_on_start=False)
        client = flask_app.test_client()

        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.get("/app").status_code, 200)
        self.assertEqual(client.get("/studio").status_code, 200)

        st = client.get("/api/state")
        self.assertEqual(st.status_code, 200)
        self.assertIn("hold_progress", st.get_json())
        self.assertIn("tracking_status", st.get_json())

        # Sentence builder API flow
        client.post("/api/clear_sentence")
        client.post("/api/add_custom_text", json={"text": "Hello"})
        client.post("/api/add_custom_text", json={"text": "world"})
        self.assertEqual(client.get("/api/state").get_json()["sentence"], "Hello world")
        client.post("/api/edit_sentence", json={"sentence": "Please help me"})
        self.assertEqual(client.get("/api/state").get_json()["sentence"], "Please help me")
        client.post("/api/remove_last_word")
        self.assertEqual(client.get("/api/state").get_json()["sentence"], "Please help")
        client.post("/api/clear_sentence")
        self.assertEqual(client.get("/api/state").get_json()["sentence"], "")

        # Speech endpoint error handling on empty text
        self.assertEqual(client.post("/api/speak", json={"sentence": "", "language": "English"}).status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
