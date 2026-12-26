import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from tetra_ai.config import WakewordConfig
from tetra_ai.wakeword import CONFIRM_BLOCKS, SETTLE_BLOCKS, WakewordDetector, _drop_half_downloads, _plain, model_path


def make_detector(scores, transcribe=None, **config):
    """モデルの代わりに、決まったスコアを順に返す検出器と、その長さのマイク音声を作る。"""
    detector = WakewordDetector(WakewordConfig(**config), transcribe)
    detector._model = Mock()
    detector._model.predict.side_effect = [{"model": score} for score in scores]
    audio = Mock()
    audio.microphone_blocks.return_value = (np.full(1280, 100, "int16") for _ in scores)
    return detector, audio


class WakewordTest(unittest.TestCase):
    def test_half_download_is_fetched_again(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            for file in ("whole.tflite", "whole.onnx", "half.tflite", "vad.onnx"):
                (folder / file).touch()
            _drop_half_downloads(folder)
            self.assertEqual({p.name for p in folder.iterdir()}, {"whole.tflite", "whole.onnx", "vad.onnx"})

    def test_returns_at_once_without_confirm_words(self):
        transcribe = Mock()
        detector, audio = make_detector([0.1, 0.9, 0.1], transcribe, confirm_words=[])
        self.assertTrue(detector.wait(audio, threading.Event()))
        self.assertEqual(detector._model.predict.call_count, 2)
        self.assertTrue(detector.confirm())
        transcribe.assert_not_called()

    def test_reacts_first_and_confirms_later(self):
        transcribe = Mock(return_value="ヘイ、テトラ。")
        scores = [0.0] * 40 + [0.4] + [0.0] * 20
        detector, audio = make_detector(
            scores, transcribe, threshold=0.2, confirm_words=["テトラ", "てとら"], confirm_hint="ヘイ、テトラ。"
        )
        self.assertTrue(detector.wait(audio, threading.Event()))
        transcribe.assert_not_called()  # 文字起こしのモデルを待たずに、すぐ合図を鳴らせる
        self.assertTrue(detector.confirm())
        transcribe.assert_called_once()
        samples, hint = transcribe.call_args.args
        self.assertEqual(len(samples), CONFIRM_BLOCKS * 1280)
        self.assertEqual(hint, "ヘイ、テトラ。")
        self.assertEqual(detector._model.predict.call_count, 41 + SETTLE_BLOCKS)

    def test_other_words_are_not_a_call(self):
        detector, audio = make_detector(
            [0.9] + [0.0] * 20, Mock(return_value="平日は無理"), confirm_words=["テトラ", "てとら"]
        )
        self.assertTrue(detector.wait(audio, threading.Event()))
        self.assertFalse(detector.confirm())
        self.assertIsNone(detector._call)  # 確かめた音は残さない

    def test_silence_is_never_transcribed(self):
        transcribe = Mock()
        detector, audio = make_detector([0.0] * 50, transcribe, confirm_words=["テトラ"])
        self.assertFalse(detector.wait(audio, threading.Event()))
        transcribe.assert_not_called()


class PlainTest(unittest.TestCase):
    def test_spellings_become_the_same(self):
        for text in ("ヘイ、テトラ！", "へい てとら", "ヘイテートラ。", "ヘイ・テトラ？"):
            with self.subTest(text):
                self.assertEqual(_plain(text), "へいてとら")
        self.assertEqual(_plain("Hey Tētora!"), "heytetora")
        self.assertNotEqual(_plain("テドラ"), _plain("テトラ"))  # 濁点は残す


class ModelPathTest(unittest.TestCase):
    def test_bundled_name_becomes_file(self):
        self.assertTrue(model_path("hey_tetra").endswith("wakewords/hey_tetra.onnx"))

    def test_other_names_are_kept(self):
        self.assertEqual(model_path("hey_jarvis"), "hey_jarvis")
        self.assertEqual(model_path("models/my.onnx"), "models/my.onnx")


if __name__ == "__main__":
    unittest.main()
